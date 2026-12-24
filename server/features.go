package main

// Browser keystrokes -> the features of the Aalto training data (same as src/typing_service.py).
//
//	keycode  browser keyCode / 255, then / keycodeDivisor (255 for runs 1-3, which scaled it twice; else 1)
//	hl[i]    release_i - press_i                 seconds
//	il[i]    press_i - release_{i-1}             (first key: -hl[0])
//	pl[i]    press_i - press_{i-1}               (first key: 0)
//	rl[i]    release_i - release_{i-1}           (first key: 0)

import (
	"math"
	"sort"
)

const (
	NumFeatures = 5
	MinKeys     = 10
	MaxKeys     = 300
)

// BadSample is a user-facing problem with submitted keystrokes.
type BadSample struct{ msg string }

func (e BadSample) Error() string { return e.msg }

func bad(msg string) error { return BadSample{msg} }

// CleanSample validates [[keyCode, press_ms, release_ms], ...] and sorts it by press time.
func CleanSample(raw [][]float64) ([][3]float64, error) {
	if len(raw) < MinKeys || len(raw) > MaxKeys {
		return nil, bad("type between 10 and 300 keys")
	}
	out := make([][3]float64, len(raw))
	for i, r := range raw {
		if len(r) != 3 {
			return nil, bad("keystrokes must be a list of [keyCode, press_ms, release_ms]")
		}
		for _, v := range r {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, bad("keystroke times must be numbers")
			}
		}
		if r[0] < 0 || r[0] > 255 {
			return nil, bad("key codes must be between 0 and 255")
		}
		out[i] = [3]float64{r[0], r[1], math.Max(r[2], r[1])} // a release can never precede its press
		if out[i][2]-out[i][1] > 60_000 {
			return nil, bad("a key was held for more than a minute")
		}
	}
	sort.SliceStable(out, func(a, b int) bool { return out[a][1] < out[b][1] })
	if out[len(out)-1][2]-out[0][1] > 300_000 {
		return nil, bad("a sample can last at most 5 minutes")
	}
	return out, nil
}

// Features returns [keycode, hl, il, pl, rl] per key, truncated to maxLen keys.
func Features(s [][3]float64, maxLen int, keycodeDivisor float64) [][NumFeatures]float64 {
	n := len(s)
	if n > maxLen {
		n = maxLen
	}
	rows := make([][NumFeatures]float64, n)
	for i := 0; i < n; i++ {
		press, release := s[i][1]/1000, s[i][2]/1000
		prevPress, prevRelease := press, release // the first key's "previous key" is itself
		if i > 0 {
			prevPress, prevRelease = s[i-1][1]/1000, s[i-1][2]/1000
		}
		code := math.Min(math.Max(s[i][0]/255, 0), 1) / keycodeDivisor
		rows[i] = [NumFeatures]float64{code, release - press, press - prevRelease, press - prevPress, release - prevRelease}
	}
	return rows
}
