package main

import (
	"crypto/subtle"
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

const maxBody = 256 << 10

type App struct {
	Room     *Room
	Sel      Selector
	Results  []byte // results/site_data.json, served as is
	AdminKey string
	Static   string // folder with the built Vue app (web/dist); "" = API only
	rngMu    sync.Mutex
	rng      *rand.Rand
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func fail(w http.ResponseWriter, err error) {
	var b BadSample
	switch {
	case errors.As(err, &b):
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
	case errors.Is(err, ErrNoProfile):
		writeJSON(w, http.StatusNotFound, map[string]string{"error": err.Error()})
	case errors.Is(err, ErrForbidden):
		writeJSON(w, http.StatusForbidden, map[string]string{"error": err.Error()})
	default:
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "server error"})
	}
}

func decode(w http.ResponseWriter, r *http.Request, v any) bool {
	r.Body = http.MaxBytesReader(w, r.Body, maxBody)
	if err := json.NewDecoder(r.Body).Decode(v); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "send a JSON object"})
		return false
	}
	return true
}

type factorView struct {
	Name       string  `json:"name"`
	EER        float64 `json:"eer"`
	Trust      float64 `json:"trust"`
	PaperTrust float64 `json:"paper_trust"`
	PaperRule  string  `json:"paper_rule"`
	Guarded    bool    `json:"guarded"`
}

func (a *App) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/results", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(a.Results)
	})
	mux.HandleFunc("POST /api/select", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Context  Context `json:"context"`
			Previous struct {
				Ours  []string `json:"ours"`
				Paper []string `json:"paper"`
			} `json:"previous"`
		}
		if !decode(w, r, &req) {
			return
		}
		c := req.Context
		if err := c.Valid(); err != nil {
			fail(w, err)
			return
		}
		factors := make([]factorView, len(Factors))
		for i, f := range Factors {
			e := a.Sel.M.EER(f, c)
			factors[i] = factorView{f, e, a.Sel.M.Trust(f, c), a.Sel.M.PaperTrust(f, c), a.Sel.M.PaperRule(f, c), e > MaxEER}
		}
		a.rngMu.Lock()
		ours := a.Sel.Select(c, req.Previous.Ours, false, a.rng)
		paper := a.Sel.Select(c, req.Previous.Paper, true, a.rng)
		a.rngMu.Unlock()
		writeJSON(w, http.StatusOK, map[string]any{"ours": ours, "paper": paper, "factors": factors,
			"required": a.Sel.M.Required, "u_max": a.Sel.M.UMax})
	})

	mux.HandleFunc("GET /api/curves", func(w http.ResponseWriter, r *http.Request) { writeJSON(w, http.StatusOK, a.Curves()) })

	// live typing challenge
	mux.HandleFunc("GET /api/room", func(w http.ResponseWriter, r *http.Request) { writeJSON(w, http.StatusOK, a.Room.Status()) })
	mux.HandleFunc("POST /api/enrol", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Name    string        `json:"name"`
			Samples [][][]float64 `json:"samples"`
		}
		if !decode(w, r, &req) {
			return
		}
		out, err := a.Room.Enrol(req.Name, req.Samples)
		if err != nil {
			fail(w, err)
			return
		}
		writeJSON(w, http.StatusOK, out)
	})
	verify := func(live bool) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				ProfileID string      `json:"profile_id"`
				Sample    [][]float64 `json:"sample"`
				Attacker  string      `json:"attacker"`
			}
			if !decode(w, r, &req) {
				return
			}
			out, err := a.Room.Verify(req.ProfileID, req.Sample, req.Attacker, live)
			if err != nil {
				fail(w, err)
				return
			}
			writeJSON(w, http.StatusOK, out)
		}
	}
	mux.HandleFunc("POST /api/verify", verify(false))
	mux.HandleFunc("POST /api/score", verify(true))
	mux.HandleFunc("POST /api/delete", func(w http.ResponseWriter, r *http.Request) {
		var req struct{ ProfileID, Token string }
		if !decode(w, r, &req) {
			return
		}
		if err := a.Room.Delete(req.ProfileID, req.Token); err != nil {
			fail(w, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]bool{"deleted": true})
	})
	mux.HandleFunc("POST /api/reset", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			AdminKey string `json:"admin_key"`
		}
		if !decode(w, r, &req) {
			return
		}
		if a.AdminKey == "" || subtle.ConstantTimeCompare([]byte(req.AdminKey), []byte(a.AdminKey)) != 1 {
			writeJSON(w, http.StatusForbidden, map[string]string{"error": "wrong admin key"})
			return
		}
		a.Room.Reset()
		writeJSON(w, http.StatusOK, map[string]bool{"reset": true})
	})
	mux.HandleFunc("/api/", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "unknown endpoint"})
	})
	if a.Static != "" {
		mux.Handle("/", a.spa())
	}
	return securityHeaders(mux)
}

// spa serves the built Vue app; unknown paths fall back to index.html.
func (a *App) spa() http.Handler {
	files := http.FileServer(http.Dir(a.Static))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := filepath.Join(a.Static, filepath.Clean("/"+r.URL.Path))
		if st, err := os.Stat(p); err != nil || st.IsDir() && !strings.HasSuffix(r.URL.Path, "/") {
			http.ServeFile(w, r, filepath.Join(a.Static, "index.html"))
			return
		}
		if strings.HasPrefix(r.URL.Path, "/assets/") {
			w.Header().Set("Cache-Control", "public, max-age=31536000, immutable") // file names carry a hash
		}
		files.ServeHTTP(w, r)
	})
}

func securityHeaders(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Referrer-Policy", "no-referrer")
		h.ServeHTTP(w, r)
	})
}

// Curves returns learned vs paper trust for a phone on Wi-Fi as light, noise and enrolment change
// (the Stage 5 figure), computed with the same trust code as the selector.
func (a *App) Curves() map[string]any {
	m := a.Sel.M
	base := Context{Device: "HD", Medium: "WL", Lux: 300, NoiseDB: 40, Babble: 0.03, Enrolled: 5}
	type pt [2]float64
	var still, walking, paperFace []pt
	for i := 0; i <= 60; i++ {
		lux := math.Pow(10, float64(i)/60*math.Log10(2000))
		c := base
		c.Lux = lux
		still = append(still, pt{lux, m.Trust("Face", c)})
		paperFace = append(paperFace, pt{lux, m.PaperTrust("Face", c)})
		c.Moving = true
		walking = append(walking, pt{lux, m.Trust("Face", c)})
	}
	voice := map[string][]pt{}
	var paperVoice []pt
	for db := 30.0; db <= 75; db += 0.5 {
		c := base
		c.NoiseDB = db
		paperVoice = append(paperVoice, pt{db, m.PaperTrust("Voice", c)})
		for name, b := range map[string]float64{"steady": 0.03, "some": 0.3, "babble": 0.57} {
			c.Babble = b
			voice[name] = append(voice[name], pt{db, m.Trust("Voice", c)})
		}
	}
	var keys []pt
	for g := 1.0; g <= 10; g += 0.25 {
		c := base
		c.Enrolled = g
		keys = append(keys, pt{g, m.Trust("Keystroke", c)})
	}
	return map[string]any{"face_still": still, "face_walking": walking, "face_paper": paperFace,
		"voice": voice, "voice_paper": paperVoice, "keystroke": keys, "keystroke_paper": m.PaperTrust("Keystroke", base)}
}
