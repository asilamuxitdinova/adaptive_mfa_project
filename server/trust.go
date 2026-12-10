package main

// The learned trust function (port of src/trust.py), read from results/trust_model.json.
//   trust = paper's device/network preference x (1 - 2 x EER measured in this situation)

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
)

var (
	Devices = []string{"FD", "PD", "HD"}
	Media   = []string{"WI", "WL", "CL"}
)

// Context is one situation: device, network, light, noise, background sound, motion, enrolment.
type Context struct {
	Device    string  `json:"device"`
	Medium    string  `json:"medium"`
	Lux       float64 `json:"lux"`
	Moving    bool    `json:"moving"`
	NoiseDB   float64 `json:"noise_db"`
	Babble    float64 `json:"babble"`
	WaterWind float64 `json:"water_wind"`
	Enrolled  float64 `json:"enrolled"`
}

type TrustModel struct {
	Face struct {
		CleanEER      float64   `json:"clean_eer"`
		Lux           []float64 `json:"lux"`
		LightEER      []float64 `json:"light_eer"`
		BlurPx        []float64 `json:"blur_px"`
		BlurEER       []float64 `json:"blur_eer"`
		WalkingBlurPx float64   `json:"walking_blur_px"`
	} `json:"face"`
	Voice struct {
		CleanEER float64   `json:"clean_eer"`
		Variant  string    `json:"variant"`
		Params   []float64 `json:"params"`
		Envs     map[string]struct {
			Babble      float64 `json:"babble"`
			WaterWind   float64 `json:"water_wind"`
			Description string  `json:"description"`
		} `json:"environment_scores"`
	} `json:"voice"`
	Keystroke struct {
		Enrolled []float64 `json:"enrolled"`
		EER      []float64 `json:"eer"`
	} `json:"keystroke"`
	Preferences map[string][]float64 `json:"preferences"`
	PaperEER    map[string]float64   `json:"paper_eer"`
	PaperTable  map[string][]float64 `json:"paper_table_ii"`
	PaperRules  struct {
		LuxRange   []float64 `json:"lux_range"`
		MaxNoiseDB float64   `json:"max_noise_db"`
		NeedsLight []string  `json:"needs_light"`
		NeedsQuiet []string  `json:"needs_quiet"`
		NeedsStill []string  `json:"needs_still"`
	} `json:"paper_rules"`
	Required float64 `json:"required_trust"`
	UMax     float64 `json:"u_max"`

	lightX, lightY []float64 // face light curve sorted by log10(lux)
}

func LoadTrustModel(path string) (*TrustModel, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m TrustModel
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(m.Face.Lux) == 0 || len(m.Voice.Params) == 0 {
		return nil, fmt.Errorf("%s: not a trust model", path)
	}
	idx := make([]int, len(m.Face.Lux))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return m.Face.Lux[idx[a]] < m.Face.Lux[idx[b]] })
	for _, i := range idx {
		m.lightX = append(m.lightX, math.Log10(m.Face.Lux[i]))
		m.lightY = append(m.lightY, m.Face.LightEER[i])
	}
	return &m, nil
}

// interp is numpy.interp: linear between points, flat beyond the ends.
func interp(x float64, xs, ys []float64) float64 {
	n := len(xs)
	if x <= xs[0] {
		return ys[0]
	}
	if x >= xs[n-1] {
		return ys[n-1]
	}
	for i := 0; i < n-1; i++ {
		if x <= xs[i+1] {
			return ys[i] + (x-xs[i])/(xs[i+1]-xs[i])*(ys[i+1]-ys[i])
		}
	}
	return ys[n-1]
}

func (m *TrustModel) FaceEER(lux float64, moving bool) float64 {
	f := m.Face
	eLight := interp(math.Log10(math.Max(lux, 1e-3)), m.lightX, m.lightY)
	blur := 0.0
	if moving {
		blur = f.WalkingBlurPx
	}
	eBlur := interp(blur, f.BlurPx, f.BlurEER)
	return math.Min(0.5, f.CleanEER+math.Max(0, eLight-f.CleanEER)+math.Max(0, eBlur-f.CleanEER))
}

func (m *TrustModel) VoiceEER(noiseDB, babble, water float64) float64 {
	d := (noiseDB - 65) / 10
	var cols []float64
	switch m.Voice.Variant {
	case "level":
		cols = []float64{1, d}
	case "level_babble_water":
		cols = []float64{1, d, babble, babble * d, water, water * d}
	default: // level_babble
		cols = []float64{1, d, babble, babble * d}
	}
	z := 0.0
	for i, c := range cols {
		z += c * m.Voice.Params[i]
	}
	return m.Voice.CleanEER + (0.5-m.Voice.CleanEER)*sigmoid(z)
}

func (m *TrustModel) KeystrokeEER(enrolled float64) float64 {
	return interp(enrolled, m.Keystroke.Enrolled, m.Keystroke.EER)
}

// EER predicted for a factor in a situation (fingerprint: the paper's value, no data exists).
func (m *TrustModel) EER(f string, c Context) float64 {
	switch f {
	case "Face":
		return m.FaceEER(c.Lux, c.Moving)
	case "Voice":
		return m.VoiceEER(c.NoiseDB, c.Babble, c.WaterWind)
	case "Keystroke":
		return m.KeystrokeEER(c.Enrolled)
	}
	return m.PaperEER[f]
}

func index(xs []string, x string) int {
	for i, v := range xs {
		if v == x {
			return i
		}
	}
	return -1
}

func contains(xs []string, x string) bool { return index(xs, x) >= 0 }

func (m *TrustModel) Preference(f string, c Context) float64 {
	p := m.Preferences[f]
	return (p[index(Devices, c.Device)] + p[3+index(Media, c.Medium)]) / 2
}

// Youden's index at the EER point: 1 for a perfect verifier, 0 for a coin flip.
func Youden(eer float64) float64 { return math.Max(0, 1-2*eer) }

func (m *TrustModel) Trust(f string, c Context) float64 {
	return m.Preference(f, c) * Youden(m.EER(f, c))
}

// PaperRule says why the paper's hard rules exclude a factor here ("" = allowed).
func (m *TrustModel) PaperRule(f string, c Context) string {
	r := m.PaperRules
	if contains(r.NeedsLight, f) && !(c.Lux >= r.LuxRange[0] && c.Lux <= r.LuxRange[1]) {
		if c.Lux < r.LuxRange[0] {
			return "too dark (rule: 100-1000 lux)"
		}
		return "too bright (rule: 100-1000 lux)"
	}
	if contains(r.NeedsQuiet, f) && c.NoiseDB > r.MaxNoiseDB {
		return "too loud (rule: 60 dB max)"
	}
	if contains(r.NeedsStill, f) && c.Moving {
		return "user moving (rule: still only)"
	}
	return ""
}

func (m *TrustModel) PaperTrust(f string, c Context) float64 {
	if m.PaperRule(f, c) != "" {
		return 0
	}
	t := m.PaperTable[f]
	return (t[index(Devices, c.Device)] + t[3+index(Media, c.Medium)]) / 2
}

func (c Context) Valid() error {
	if index(Devices, c.Device) < 0 || index(Media, c.Medium) < 0 {
		return bad("unknown device or network")
	}
	for _, v := range []float64{c.Lux, c.NoiseDB, c.Babble, c.WaterWind, c.Enrolled} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return bad("situation values must be numbers")
		}
	}
	return nil
}
