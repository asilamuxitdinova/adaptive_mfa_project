"""Live typing challenge: browser keystrokes -> dataset features, the room logic, and the HTTP API."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from src.typing_service import (PROFILE_TTL, BadSample, Embedder, TypingRoom, clean_sample, timing_features,
                                to_keystroke_set)

torch = pytest.importorskip("torch")


def typed(rng, hold=110, gap=60, n=40, start=1000.0, codes=None):
    """A fake typed sentence: [keyCode, press_ms, release_ms] per key with a personal rhythm."""
    rows, t = [], start
    for i in range(n):
        h = max(20.0, rng.normal(hold, 12))
        rows.append([codes[i % len(codes)] if codes else 65 + i % 26, t, t + h])
        t += h + rng.normal(gap, 15)
    return rows


def test_timing_features_match_the_aalto_definitions():
    sample = clean_sample([[72, 0, 100], [69, 150, 230], [32, 200, 400], [76, 450, 520]] + [[65, 600 + 100 * i, 650 + 100 * i] for i in range(8)])
    codes, (hl, il, pl, rl) = timing_features(sample)
    assert codes[0] == pytest.approx(72 / 255)
    assert hl[:4] == pytest.approx([0.1, 0.08, 0.2, 0.07])
    assert il[0] == pytest.approx(-hl[0]) and pl[0] == 0 and rl[0] == 0      # first key: previous key is itself
    assert np.allclose(pl[1:], hl[:-1] + il[1:])                             # relations verified on the dataset
    assert np.allclose(rl[1:], il[1:] + hl[1:])
    assert il[2] == pytest.approx(0.2 - 0.23)                                # overlapping keys: negative gap


def test_keycode_scaling_follows_the_checkpoint(checkpoint):
    sample = [clean_sample(typed(np.random.default_rng(0), codes=[84]))]
    data = to_keystroke_set(sample, max_len=50)
    assert data.x.shape == (1, 50, 5) and data.lengths[0] == 40
    assert data.x[0, 0, 0] == pytest.approx(84 / 255)
    assert to_keystroke_set(sample, 50, 255).x[0, 0, 0] == pytest.approx(84 / 255 / 255)
    assert Embedder(checkpoint).keycode_divisor == 255                       # runs 1-3 have no entry
    ckpt = torch.load(checkpoint, weights_only=False)
    torch.save({**ckpt, "keycode_divisor": 1.0}, checkpoint)
    assert Embedder(checkpoint).keycode_divisor == 1


def test_clean_sample_sorts_and_rejects_bad_input():
    rng = np.random.default_rng(1)
    rows = typed(rng)
    shuffled = rows[::-1]
    assert np.array_equal(clean_sample(shuffled), clean_sample(rows))
    for bad in ([[65, 0, 10]] * 3, "keys", [[300, 0, 10]] * 12, [[65, 0, 70_000]] * 12):
        with pytest.raises(BadSample):
            clean_sample(bad)
    assert clean_sample([[65, 10, 9]] * 12)[0, 2] == 10                       # release before press: clipped
    assert len(clean_sample([[16, 0, 9000]] + [[65, 9000 + i, 9050 + i] for i in range(11)])) == 12   # long hold ok


def rhythm_embed(samples):
    """Stand-in embedder: the direction encodes the typist's mean hold and gap times."""
    out = []
    for s in samples:
        _, (hl, il, _, _) = timing_features(s)
        v = np.array([np.cos(hl.mean() * 25), np.sin(hl.mean() * 25), np.cos(il.mean() * 25), np.sin(il.mean() * 25)])
        out.append(v / np.linalg.norm(v))
    return np.array(out)


def test_room_accepts_the_owner_rejects_an_impostor_and_keeps_score():
    now = [0.0]
    room = TypingRoom(rhythm_embed, threshold=0.9, clock=lambda: now[0])
    rng = np.random.default_rng(2)
    me = room.enrol("Asila", [typed(rng, hold=110, gap=60) for _ in range(5)])
    other = room.enrol("Doniyor", [typed(rng, hold=60, gap=180) for _ in range(5)])
    assert room.verify(me["id"], typed(rng, hold=110, gap=60))["accepted"]
    attack = room.verify(me["id"], typed(rng, hold=60, gap=180), attacker="Doniyor")
    assert not attack["accepted"]
    room.verify(me["id"], typed(rng), live=True)                             # live scoring is not recorded
    st = room.status()
    assert st["genuine"] == {"attempts": 1, "accepted": 1} and st["impostor"] == {"attempts": 1, "accepted": 0}
    assert st["closest"][0]["attacker"] == "Doniyor" and [p["name"] for p in st["profiles"]] == ["Asila", "Doniyor"]
    with pytest.raises(PermissionError):
        room.delete(other["id"], "wrong")
    room.delete(other["id"], other["token"])
    now[0] = PROFILE_TTL + 1                                                  # profiles expire
    assert room.status()["profiles"] == []
    with pytest.raises(KeyError):
        room.verify(me["id"], typed(rng))


def test_enrol_needs_a_name_and_five_samples():
    room = TypingRoom(rhythm_embed, 0.9)
    rng = np.random.default_rng(3)
    with pytest.raises(BadSample):
        room.enrol("  ", [typed(rng) for _ in range(5)])
    with pytest.raises(BadSample):
        room.enrol("A", [typed(rng) for _ in range(3)])
    assert room.enrol("x" * 50, [typed(rng) for _ in range(5)])["name"] == "x" * 24


@pytest.fixture
def checkpoint(tmp_path):
    from src.verifiers.keystroke import build_model
    model = build_model(5, hidden=16, embedding=8)
    path = tmp_path / "k.pt"
    torch.save({"state_dict": model.state_dict(), "config": model.config, "max_len": 50,
                "standardizer": {"mean": [0, 0.09, 0.09, 0.18, 0.18], "std": [1, 0.3, 0.4, 0.3, 0.3]}}, path)
    return path


def test_embedder_returns_unit_vectors(checkpoint):
    emb = Embedder(checkpoint)([clean_sample(typed(np.random.default_rng(4))) for _ in range(3)])
    assert emb.shape == (3, 8) and np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-5)


def test_http_api_end_to_end(checkpoint, tmp_path):
    from http.server import ThreadingHTTPServer
    import scripts.serve_typing_api as api
    room = TypingRoom(Embedder(checkpoint), threshold=0.5)
    (tmp_path / "index.html").write_text("<p>hello</p>")
    server = ThreadingHTTPServer(("127.0.0.1", 0), api.make_handler(room, "secret", tmp_path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, payload=None):
        req = urllib.request.Request(base + path, data=None if payload is None else json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    rng = np.random.default_rng(5)
    try:
        status, me = call("/api/enrol", {"name": "Sogdiana", "samples": [typed(rng) for _ in range(5)]})
        assert status == 200 and set(me) == {"id", "name", "token", "self_similarity"}
        status, out = call("/api/verify", {"profile_id": me["id"], "sample": typed(rng)})
        assert status == 200 and set(out) == {"score", "threshold", "accepted"}
        assert call("/api/score", {"profile_id": me["id"], "sample": typed(rng)})[0] == 200
        assert call("/api/verify", {"profile_id": me["id"], "sample": [[1, 2]]})[0] == 400
        assert call("/api/verify", {"profile_id": "nope", "sample": typed(rng)})[0] == 404
        assert call("/api/reset", {"admin_key": "wrong"})[0] == 403
        status, st = call("/api/status")
        assert st["genuine"]["attempts"] == 1 and st["profiles"][0]["name"] == "Sogdiana"
        assert call("/api/reset", {"admin_key": "secret"})[0] == 200
        assert call("/api/status")[1]["profiles"] == []
        with urllib.request.urlopen(base + "/index.html") as r:                   # --static serves the website
            assert b"hello" in r.read()
    finally:
        server.shutdown()
