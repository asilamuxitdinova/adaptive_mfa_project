package main

// The adaptive factor selector (port of src/selector.py): the paper's rules (reach trust 2.5 with few
// factors, never repeat the previous set, random among near-best sets), fed either the paper's trust
// or our learned trust plus a 5% EER usability guard.

import (
	"math"
	"math/rand/v2"
	"sort"
	"strings"
)

var Factors = []string{"Face", "Voice", "Keystroke", "Fingerprint"}

const (
	SizePenalty   = 0.15
	RepeatPenalty = 1.0
	NearBest      = 0.10
	MaxEER        = 0.05
)

type Selector struct{ M *TrustModel }

type Choice struct {
	Set        []string `json:"set"`
	Trust      float64  `json:"trust"`
	OK         bool     `json:"ok"`
	RepeatOnly bool     `json:"repeat_only"`
	Genuine    float64  `json:"genuine"`
	Impostor   float64  `json:"impostor"`
}

func (s Selector) factorTrust(f string, c Context, paper bool) float64 {
	if paper {
		return s.M.PaperTrust(f, c)
	}
	return s.M.Trust(f, c)
}

func (s Selector) SetTrust(set []string, c Context, paper bool) float64 {
	t := 0.0
	for _, f := range set {
		t += s.factorTrust(f, c, paper)
	}
	return math.Min(s.M.UMax, t)
}

// Candidates lists usable sets of 1-3 factors in itertools.combinations order.
func (s Selector) Candidates(c Context, paper bool) [][]string {
	var usable []string
	for _, f := range Factors {
		if s.factorTrust(f, c, paper) > 0 && (paper || s.M.EER(f, c) <= MaxEER) {
			usable = append(usable, f)
		}
	}
	var out [][]string
	for k := 1; k <= 3; k++ { // like itertools: all 1-sets, then 2-sets, then 3-sets
		out = append(out, combinations(usable, k)...)
	}
	return out
}

func combinations(items []string, k int) [][]string {
	var out [][]string
	var rec func(start int, cur []string)
	rec = func(start int, cur []string) {
		if len(cur) == k {
			out = append(out, append([]string{}, cur...))
			return
		}
		for i := start; i < len(items); i++ {
			rec(i+1, append(cur, items[i]))
		}
	}
	rec(0, nil)
	return out
}

func sameSet(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for _, x := range a {
		if !contains(b, x) {
			return false
		}
	}
	return true
}

func (s Selector) outcome(set []string, c Context) (genuine, impostor float64) {
	genuine, impostor = 1, 1
	for _, f := range set {
		e := s.M.EER(f, c)
		genuine *= 1 - e
		impostor *= e
	}
	if len(set) == 0 {
		impostor = 1
	}
	return
}

// Select picks a set for this login; previous is the set chosen at the last login.
func (s Selector) Select(c Context, previous []string, paper bool, rng *rand.Rand) Choice {
	type scored struct {
		score float64
		set   []string
	}
	var ok []scored
	var fallback []scored
	for _, set := range s.Candidates(c, paper) {
		t := s.SetTrust(set, c, paper)
		fallback = append(fallback, scored{t, set})
		if t < s.M.Required || (len(previous) > 0 && sameSet(set, previous)) {
			continue
		}
		overlap := 0.0
		if len(previous) > 0 {
			inter, union := 0, map[string]bool{}
			for _, f := range set {
				union[f] = true
				if contains(previous, f) {
					inter++
				}
			}
			for _, f := range previous {
				union[f] = true
			}
			overlap = float64(inter) / float64(len(union))
		}
		ok = append(ok, scored{t - SizePenalty*float64(len(set)) - RepeatPenalty*overlap, set})
	}
	var choice Choice
	if len(ok) == 0 {
		// nothing new reaches the required trust: use the strongest set (Python: max of (trust, set))
		sort.SliceStable(fallback, func(a, b int) bool {
			if fallback[a].score != fallback[b].score {
				return fallback[a].score > fallback[b].score
			}
			return strings.Join(fallback[a].set, ",") > strings.Join(fallback[b].set, ",")
		})
		choice.Set = []string{}
		if len(fallback) > 0 {
			choice.Set = fallback[0].set
			choice.RepeatOnly = fallback[0].score >= s.M.Required
		}
	} else {
		best := math.Inf(-1)
		for _, x := range ok {
			best = math.Max(best, x.score)
		}
		var near [][]string
		for _, x := range ok {
			if x.score >= best-NearBest {
				near = append(near, x.set)
			}
		}
		choice.Set, choice.OK = near[rng.IntN(len(near))], true
	}
	choice.Trust = s.SetTrust(choice.Set, c, paper)
	choice.Genuine, choice.Impostor = s.outcome(choice.Set, c)
	return choice
}

// CanReach says whether any usable set (repeats allowed) reaches the required trust.
func (s Selector) CanReach(c Context, paper bool) bool {
	for _, set := range s.Candidates(c, paper) {
		if s.SetTrust(set, c, paper) >= s.M.Required {
			return true
		}
	}
	return false
}
