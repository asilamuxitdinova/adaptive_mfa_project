// Command mfaweb serves the project website (the Vue app in web/dist) and its API:
//
//	GET  /api/results   numbers of all stages (results/site_data.json, from scripts/build_website.py)
//	POST /api/select    which factors our method and the paper's method choose in a situation
//	GET  /api/room      live typing challenge: profiles, acceptance rates, leaderboard
//	POST /api/enrol, /api/verify, /api/score, /api/delete, /api/reset
//
// Run from the project root:
//
//	go run ./server -static web/dist            (http://127.0.0.1:8001)
//
// It needs models/keystroke_typenet.json (scripts/export_go_model.py) and results/trust_model.json.
package main

import (
	"flag"
	"log"
	"math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

func main() {
	addr := flag.String("addr", "127.0.0.1:8001", "listen address")
	model := flag.String("model", "models/keystroke_typenet.json", "keystroke model exported for Go")
	results := flag.String("results", "results", "results folder (trust_model.json, site_data.json)")
	static := flag.String("static", "", "folder with the built website (web/dist); empty = API only")
	flag.Parse()

	km, err := LoadKeystrokeModel(*model)
	if err != nil {
		log.Fatalf("keystroke model: %v (export it with scripts/export_go_model.py)", err)
	}
	tm, err := LoadTrustModel(filepath.Join(*results, "trust_model.json"))
	if err != nil {
		log.Fatalf("trust model: %v", err)
	}
	site, err := os.ReadFile(filepath.Join(*results, "site_data.json"))
	if err != nil {
		log.Fatalf("site data: %v (build it with scripts/build_website.py)", err)
	}
	app := &App{Room: NewRoom(km, km.Threshold), Sel: Selector{tm}, Results: site,
		AdminKey: os.Getenv("TYPING_ADMIN_KEY"), Static: *static,
		rng: rand.New(rand.NewPCG(uint64(time.Now().UnixNano()), 7))}
	srv := &http.Server{Addr: *addr, Handler: app.Routes(), ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout: 15 * time.Second, WriteTimeout: 30 * time.Second}
	log.Printf("mfaweb on http://%s | keystroke threshold %.4f | reset %v | static %q",
		*addr, km.Threshold, app.AdminKey != "", *static)
	log.Fatal(srv.ListenAndServe())
}
