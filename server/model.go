package main

// The trained keystroke model (TypeNet-style: 2-layer LSTM + linear head), re-implemented in plain Go
// from weights exported by scripts/export_go_model.py, so the server needs no Python at runtime.
// server/testdata/parity.json holds PyTorch outputs; model_test.go checks that Go gives the same.

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

type lstmLayer struct {
	hidden int
	wih    [][]float64 // 4*hidden x input, gate order i, f, g, o (PyTorch)
	whh    [][]float64 // 4*hidden x hidden
	bias   []float64   // bias_ih + bias_hh
}

// KeystrokeModel turns standardized key sequences into unit-length 128-number embeddings.
type KeystrokeModel struct {
	MaxLen         int
	Threshold      float64
	mean, std      []float64
	keycodeDivisor float64
	layers         []lstmLayer
	headW          [][]float64
	headB          []float64
}

type modelFile struct {
	MaxLen         int     `json:"max_len"`
	Threshold      float64 `json:"threshold"`
	KeycodeDivisor float64 `json:"keycode_divisor"` // missing in exports of runs 1-3
	Standardizer   struct {
		Mean []float64 `json:"mean"`
		Std  []float64 `json:"std"`
	} `json:"standardizer"`
	LSTM []struct {
		WeightIH [][]float64 `json:"weight_ih"`
		WeightHH [][]float64 `json:"weight_hh"`
		BiasIH   []float64   `json:"bias_ih"`
		BiasHH   []float64   `json:"bias_hh"`
	} `json:"lstm"`
	Head struct {
		Weight [][]float64 `json:"weight"`
		Bias   []float64   `json:"bias"`
	} `json:"head"`
}

// LoadKeystrokeModel reads models/keystroke_typenet.json.
func LoadKeystrokeModel(path string) (*KeystrokeModel, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var f modelFile
	if err := json.Unmarshal(raw, &f); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(f.LSTM) == 0 || len(f.Standardizer.Mean) != NumFeatures {
		return nil, fmt.Errorf("%s: not a keystroke model export", path)
	}
	m := &KeystrokeModel{MaxLen: f.MaxLen, Threshold: f.Threshold, mean: f.Standardizer.Mean,
		std: f.Standardizer.Std, headW: f.Head.Weight, headB: f.Head.Bias}
	if m.keycodeDivisor = f.KeycodeDivisor; m.keycodeDivisor == 0 {
		m.keycodeDivisor = 255
	}
	for _, l := range f.LSTM {
		bias := make([]float64, len(l.BiasIH))
		for i := range bias {
			bias[i] = l.BiasIH[i] + l.BiasHH[i]
		}
		m.layers = append(m.layers, lstmLayer{hidden: len(l.WeightHH[0]), wih: l.WeightIH, whh: l.WeightHH, bias: bias})
	}
	return m, nil
}

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// run feeds a sequence through one LSTM layer and returns the hidden state at every step.
func (l *lstmLayer) run(seq [][]float64) [][]float64 {
	H := l.hidden
	h, c := make([]float64, H), make([]float64, H)
	gates := make([]float64, 4*H)
	out := make([][]float64, len(seq))
	for t, x := range seq {
		for g := 0; g < 4*H; g++ {
			s := l.bias[g]
			for j, v := range x {
				s += l.wih[g][j] * v
			}
			for j, v := range h {
				s += l.whh[g][j] * v
			}
			gates[g] = s
		}
		next := make([]float64, H)
		for k := 0; k < H; k++ {
			i, f := sigmoid(gates[k]), sigmoid(gates[H+k])
			g, o := math.Tanh(gates[2*H+k]), sigmoid(gates[3*H+k])
			c[k] = f*c[k] + i*g
			next[k] = o * math.Tanh(c[k])
		}
		h = next
		out[t] = next
	}
	return out
}

// Embed maps one cleaned sample (see features.go) to a unit-length embedding.
func (m *KeystrokeModel) Embed(sample [][3]float64) []float64 {
	rows := Features(sample, m.MaxLen, m.keycodeDivisor)
	seq := make([][]float64, len(rows))
	for t, r := range rows {
		x := make([]float64, NumFeatures)
		for j := range r {
			x[j] = (r[j] - m.mean[j]) / m.std[j]
		}
		seq[t] = x
	}
	for i := range m.layers {
		seq = m.layers[i].run(seq) // packed sequence: only the real keys are processed
	}
	last := seq[len(seq)-1]
	emb := make([]float64, len(m.headB))
	norm := 0.0
	for i := range emb {
		s := m.headB[i]
		for j, v := range last {
			s += m.headW[i][j] * v
		}
		emb[i] = s
		norm += s * s
	}
	norm = math.Max(math.Sqrt(norm), 1e-12)
	for i := range emb {
		emb[i] /= norm
	}
	return emb
}

// EmbedAll embeds several samples (the Embedder interface used by the typing room).
func (m *KeystrokeModel) EmbedAll(samples [][][3]float64) [][]float64 {
	out := make([][]float64, len(samples))
	for i, s := range samples {
		out[i] = m.Embed(s)
	}
	return out
}
