package main

// The live typing challenge (same rules as src/typing_service.py): people enrol with 5 typed
// sentences, then log in as themselves or try to log in as someone else. Only embeddings are kept,
// in memory, for 12 hours.

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	EnrolSamples = 5
	MaxProfiles  = 200
	ProfileTTL   = 12 * time.Hour
	NameLen      = 24
)

var (
	ErrNoProfile = errors.New("this profile does not exist (it may have expired or been deleted)")
	ErrForbidden = errors.New("wrong token for this profile")
)

// Embedder turns cleaned samples into unit-length embeddings (the keystroke model, or a stub in tests).
type Embedder interface {
	EmbedAll(samples [][][3]float64) [][]float64
}

type Profile struct {
	ID, Name, Token string
	emb             [][]float64
	Created         time.Time
	SelfSimilarity  float64
}

type Attempt struct {
	Attacker string  `json:"attacker"`
	Target   string  `json:"target"`
	Score    float64 `json:"score"`
	Accepted bool    `json:"accepted"`
	impostor bool
	at       time.Time
}

type Room struct {
	mu        sync.Mutex
	embed     Embedder
	Threshold float64
	profiles  map[string]*Profile
	attempts  []Attempt
	now       func() time.Time
}

func NewRoom(e Embedder, threshold float64) *Room {
	return &Room{embed: e, Threshold: threshold, profiles: map[string]*Profile{}, now: time.Now}
}

func randomID(n int) string {
	b := make([]byte, n)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

func cleanName(name string) (string, error) {
	name = strings.Join(strings.Fields(name), " ")
	if r := []rune(name); len(r) > NameLen {
		name = string(r[:NameLen])
	}
	if name == "" {
		return "", bad("enter a name")
	}
	return name, nil
}

func dot(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func (r *Room) expire() {
	for id, p := range r.profiles {
		if r.now().Sub(p.Created) > ProfileTTL {
			delete(r.profiles, id)
		}
	}
}

func (r *Room) Enrol(name string, raw [][][]float64) (map[string]any, error) {
	name, err := cleanName(name)
	if err != nil {
		return nil, err
	}
	if len(raw) != EnrolSamples {
		return nil, bad("enrol with exactly 5 typed sentences")
	}
	samples := make([][][3]float64, len(raw))
	for i, s := range raw {
		if samples[i], err = CleanSample(s); err != nil {
			return nil, err
		}
	}
	emb := r.embed.EmbedAll(samples)
	sum, n := 0.0, 0
	for i := range emb {
		for j := range emb {
			if i != j {
				sum += dot(emb[i], emb[j])
				n++
			}
		}
	}
	tok := make([]byte, 16)
	_, _ = rand.Read(tok)
	p := &Profile{ID: randomID(6), Name: name, Token: base64.RawURLEncoding.EncodeToString(tok), emb: emb,
		SelfSimilarity: sum / float64(n)}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.expire()
	if len(r.profiles) >= MaxProfiles {
		return nil, bad("the room is full; ask the presenter to reset it")
	}
	p.Created = r.now()
	r.profiles[p.ID] = p
	return map[string]any{"id": p.ID, "name": p.Name, "token": p.Token, "self_similarity": p.SelfSimilarity}, nil
}

// Verify scores a login on profile id. attacker == "" means the owner is logging in; live only scores.
func (r *Room) Verify(id string, raw [][]float64, attacker string, live bool) (map[string]any, error) {
	r.mu.Lock()
	r.expire()
	p, ok := r.profiles[id]
	r.mu.Unlock()
	if !ok {
		return nil, ErrNoProfile
	}
	s, err := CleanSample(raw)
	if err != nil {
		return nil, err
	}
	e := r.embed.EmbedAll([][][3]float64{s})[0]
	score := 0.0
	for _, pe := range p.emb {
		score += dot(pe, e)
	}
	score /= float64(len(p.emb))
	accepted := score >= r.Threshold
	out := map[string]any{"score": score, "threshold": r.Threshold, "accepted": accepted}
	if live {
		return out, nil
	}
	a := Attempt{Attacker: p.Name, Target: p.Name, Score: score, Accepted: accepted, at: r.now()}
	if attacker != "" {
		name, err := cleanName(attacker)
		if err != nil {
			return nil, err
		}
		a.Attacker, a.impostor = name, true
	}
	r.mu.Lock()
	r.attempts = append(r.attempts, a)
	r.mu.Unlock()
	return out, nil
}

func (r *Room) Delete(id, token string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	p, ok := r.profiles[id]
	if !ok {
		return ErrNoProfile
	}
	if subtle.ConstantTimeCompare([]byte(p.Token), []byte(token)) != 1 {
		return ErrForbidden
	}
	delete(r.profiles, id)
	return nil
}

func (r *Room) Reset() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.profiles = map[string]*Profile{}
	r.attempts = nil
}

type counts struct {
	Attempts int `json:"attempts"`
	Accepted int `json:"accepted"`
}

func (r *Room) Status() map[string]any {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.expire()
	profiles := make([]*Profile, 0, len(r.profiles))
	for _, p := range r.profiles {
		profiles = append(profiles, p)
	}
	sort.Slice(profiles, func(a, b int) bool { return profiles[a].Created.Before(profiles[b].Created) })
	list := make([]map[string]string, len(profiles))
	for i, p := range profiles {
		list[i] = map[string]string{"id": p.ID, "name": p.Name}
	}
	var gen, imp counts
	fooled, closest := []Attempt{}, []Attempt{}
	for _, a := range r.attempts {
		c := &gen
		if a.impostor {
			c = &imp
			if a.Accepted {
				fooled = append(fooled, a)
			} else {
				closest = append(closest, a)
			}
		}
		c.Attempts++
		if a.Accepted {
			c.Accepted++
		}
	}
	byScore := func(xs []Attempt) { sort.SliceStable(xs, func(a, b int) bool { return xs[a].Score > xs[b].Score }) }
	byScore(fooled)
	byScore(closest)
	recent := []Attempt{}
	for i := len(r.attempts) - 1; i >= 0 && len(recent) < 8; i-- {
		recent = append(recent, r.attempts[i])
	}
	top := func(xs []Attempt, n int) []Attempt {
		if len(xs) > n {
			return xs[:n]
		}
		return xs
	}
	return map[string]any{"threshold": r.Threshold, "profiles": list, "genuine": gen, "impostor": imp,
		"fooled": top(fooled, 10), "closest": top(closest, 5), "recent": recent}
}
