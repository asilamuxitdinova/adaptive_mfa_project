package main

import (
	"bytes"
	"encoding/json"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"sort"
	"strings"
	"testing"
	"time"
)

type parityFile struct {
	Threshold float64 `json:"threshold"`
	Keystroke []struct {
		Sample    [][]float64 `json:"sample"`
		Embedding []float64   `json:"embedding"`
	} `json:"keystroke"`
	Contexts []struct {
		Context Context `json:"context"`
		Factors map[string]struct {
			EER        float64 `json:"eer"`
			Trust      float64 `json:"trust"`
			PaperTrust float64 `json:"paper_trust"`
		} `json:"factors"`
		CanReach  map[string]bool `json:"can_reach"`
		BestFirst map[string]*struct {
			Score float64  `json:"score"`
			Set   []string `json:"set"`
		} `json:"best_first"`
	} `json:"contexts"`
}

func loadParity(t *testing.T) parityFile {
	raw, err := os.ReadFile("testdata/parity.json")
	if err != nil {
		t.Fatal(err)
	}
	var p parityFile
	if err := json.Unmarshal(raw, &p); err != nil {
		t.Fatal(err)
	}
	return p
}

func modelPath() string {
	if p := os.Getenv("MFA_MODEL"); p != "" {
		return p
	}
	return "../models/keystroke_typenet.json"
}

// The Go LSTM gives the same embeddings as PyTorch for the same browser keystrokes.
func TestKeystrokeModelMatchesPyTorch(t *testing.T) {
	m, err := LoadKeystrokeModel(modelPath())
	if err != nil {
		t.Skipf("model export not available (%v); run scripts/export_go_model.py or set MFA_MODEL", err)
	}
	p := loadParity(t)
	if math.Abs(m.Threshold-p.Threshold) > 1e-9 {
		t.Fatalf("threshold %v, want %v", m.Threshold, p.Threshold)
	}
	for i, k := range p.Keystroke {
		s, err := CleanSample(k.Sample)
		if err != nil {
			t.Fatal(err)
		}
		got := m.Embed(s)
		worst := 0.0
		for j := range got {
			worst = math.Max(worst, math.Abs(got[j]-k.Embedding[j]))
		}
		if worst > 1e-5 {
			t.Errorf("sample %d: largest difference from PyTorch %.2e", i, worst)
		}
	}
}

// EER, trust and paper trust match src/trust.py; selection matches src/selector.py.
func TestTrustAndSelectorMatchPython(t *testing.T) {
	tm, err := LoadTrustModel("../results/trust_model.json")
	if err != nil {
		t.Skipf("trust model not available: %v", err)
	}
	sel := Selector{tm}
	for i, c := range loadParity(t).Contexts {
		for f, want := range c.Factors {
			got := [3]float64{tm.EER(f, c.Context), tm.Trust(f, c.Context), tm.PaperTrust(f, c.Context)}
			exp := [3]float64{want.EER, want.Trust, want.PaperTrust}
			for k := range got {
				if math.Abs(got[k]-exp[k]) > 1e-9 {
					t.Errorf("situation %d %s value %d: got %v want %v", i, f, k, got[k], exp[k])
				}
			}
		}
		for kind, paper := range map[string]bool{"learned": false, "paper": true} {
			if sel.CanReach(c.Context, paper) != c.CanReach[kind] {
				t.Errorf("situation %d %s: can_reach differs", i, kind)
			}
			best := c.BestFirst[kind]
			bestScore, found := math.Inf(-1), false
			for _, set := range sel.Candidates(c.Context, paper) {
				if tr := sel.SetTrust(set, c.Context, paper); tr >= tm.Required {
					bestScore, found = math.Max(bestScore, tr-SizePenalty*float64(len(set))), true
				}
			}
			if (best != nil) != found || best != nil && math.Abs(best.Score-bestScore) > 1e-9 {
				t.Errorf("situation %d %s: best score %v, want %+v", i, kind, bestScore, best)
			}
		}
	}
}

func TestFeaturesMatchTheAaltoDefinitions(t *testing.T) {
	raw := [][]float64{{72, 0, 100}, {69, 150, 230}, {32, 200, 400}, {76, 450, 520}}
	for i := 0; i < 8; i++ {
		raw = append(raw, []float64{65, float64(600 + 100*i), float64(650 + 100*i)})
	}
	s, err := CleanSample(raw)
	if err != nil {
		t.Fatal(err)
	}
	if old := Features(s, 50, 255); math.Abs(old[0][0]-72.0/255/255) > 1e-12 {
		t.Fatalf("legacy key code: %v", old[0][0])
	}
	f := Features(s, 50, 1)
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-12 }
	if !near(f[0][0], 72.0/255) || !near(f[0][1], 0.1) || !near(f[0][2], -0.1) || f[0][3] != 0 || f[0][4] != 0 {
		t.Fatalf("first key: %v", f[0])
	}
	for i := 1; i < len(f); i++ {
		if !near(f[i][3], f[i-1][1]+f[i][2]) || !near(f[i][4], f[i][2]+f[i][1]) {
			t.Fatalf("key %d breaks pl = hl[i-1] + il[i] or rl = il + hl: %v", i, f[i])
		}
	}
	if _, err := CleanSample(raw[:3]); err == nil {
		t.Fatal("too few keys accepted")
	}
	if _, err := CleanSample(append(raw[:11:11], []float64{300, 0, 1})); err == nil {
		t.Fatal("key code 300 accepted")
	}
}

// stubEmbed: the direction encodes the typist's mean hold time.
type stubEmbed struct{}

func (stubEmbed) EmbedAll(samples [][][3]float64) [][]float64 {
	out := make([][]float64, len(samples))
	for i, s := range samples {
		h := 0.0
		for _, k := range s {
			h += k[2] - k[1]
		}
		h /= float64(len(s))
		out[i] = []float64{math.Cos(h / 40), math.Sin(h / 40)}
	}
	return out
}

func typed(hold float64, n int) [][]float64 {
	rows, t := [][]float64{}, 1000.0
	for i := 0; i < n; i++ {
		rows = append(rows, []float64{float64(65 + i%26), t, t + hold})
		t += hold + 60
	}
	return rows
}

func TestRoomAcceptsOwnerRejectsImpostorAndExpires(t *testing.T) {
	now := time.Unix(0, 0)
	r := NewRoom(stubEmbed{}, 0.9)
	r.now = func() time.Time { return now }
	me, err := r.Enrol("  Asila  ", [][][]float64{typed(100, 40), typed(100, 40), typed(100, 40), typed(100, 40), typed(100, 40)})
	if err != nil || me["name"] != "Asila" {
		t.Fatal(err, me)
	}
	id := me["id"].(string)
	if out, _ := r.Verify(id, typed(100, 40), "", false); !out["accepted"].(bool) {
		t.Fatal("owner rejected")
	}
	if out, _ := r.Verify(id, typed(30, 40), "Doniyor", false); out["accepted"].(bool) {
		t.Fatal("impostor accepted")
	}
	_, _ = r.Verify(id, typed(100, 40), "", true) // live: not recorded
	st := r.Status()
	if st["genuine"].(counts) != (counts{1, 1}) || st["impostor"].(counts) != (counts{1, 0}) {
		t.Fatalf("counts %v %v", st["genuine"], st["impostor"])
	}
	if err := r.Delete(id, "wrong"); err != ErrForbidden {
		t.Fatal("deleted with a wrong token")
	}
	now = now.Add(ProfileTTL + time.Minute)
	if _, err := r.Verify(id, typed(100, 40), "", false); err != ErrNoProfile {
		t.Fatal("profile did not expire")
	}
}

func TestAPI(t *testing.T) {
	tm, err := LoadTrustModel("../results/trust_model.json")
	if err != nil {
		t.Skipf("trust model not available: %v", err)
	}
	app := &App{Room: NewRoom(stubEmbed{}, 0.9), Sel: Selector{tm}, Results: []byte(`{"ok":true}`),
		AdminKey: "secret", rng: rand.New(rand.NewPCG(1, 2))}
	srv := httptest.NewServer(app.Routes())
	defer srv.Close()
	call := func(method, path string, body any) (int, map[string]any) {
		var buf bytes.Buffer
		_ = json.NewEncoder(&buf).Encode(body)
		req, _ := http.NewRequest(method, srv.URL+path, &buf)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		var out map[string]any
		_ = json.NewDecoder(resp.Body).Decode(&out)
		return resp.StatusCode, out
	}
	ctx := map[string]any{"device": "HD", "medium": "WL", "lux": 30, "moving": false, "noise_db": 40, "babble": 0.03, "enrolled": 5}
	code, out := call("POST", "/api/select", map[string]any{"context": ctx})
	if code != 200 {
		t.Fatalf("select: %d %v", code, out)
	}
	paperSet := out["paper"].(map[string]any)["set"].([]any)
	for _, f := range paperSet {
		if f == "Face" {
			t.Fatal("paper's method used face at 30 lux")
		}
	}
	factors := out["factors"].([]any)
	if face := factors[0].(map[string]any); face["paper_trust"].(float64) != 0 || face["trust"].(float64) < 1 {
		t.Fatalf("face at 30 lux: %v", face)
	}
	if code, _ := call("POST", "/api/select", map[string]any{"context": map[string]any{"device": "XX"}}); code != 400 {
		t.Fatal("bad device accepted")
	}
	samples := [][][]float64{typed(100, 40), typed(100, 40), typed(100, 40), typed(100, 40), typed(100, 40)}
	code, me := call("POST", "/api/enrol", map[string]any{"name": "Sogdiana", "samples": samples})
	if code != 200 {
		t.Fatalf("enrol: %d %v", code, me)
	}
	if code, out := call("POST", "/api/verify", map[string]any{"profile_id": me["id"], "sample": typed(100, 40)}); code != 200 || out["accepted"] != true {
		t.Fatalf("verify: %d %v", code, out)
	}
	if code, _ := call("POST", "/api/verify", map[string]any{"profile_id": "nope", "sample": typed(100, 40)}); code != 404 {
		t.Fatal("unknown profile")
	}
	if code, _ := call("POST", "/api/reset", map[string]any{"admin_key": "wrong"}); code != 403 {
		t.Fatal("reset with wrong key")
	}
	code, room := call("GET", "/api/room", nil)
	names := []string{}
	for _, p := range room["profiles"].([]any) {
		names = append(names, p.(map[string]any)["name"].(string))
	}
	sort.Strings(names)
	if code != 200 || strings.Join(names, ",") != "Sogdiana" {
		t.Fatalf("room: %v", room)
	}
	if code, _ := call("POST", "/api/reset", map[string]any{"admin_key": "secret"}); code != 200 {
		t.Fatal("reset failed")
	}
	if code, out := call("GET", "/api/results", nil); code != 200 || out["ok"] != true {
		t.Fatal("results")
	}
}
