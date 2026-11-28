package yiicaptcha

import (
	"context"
	"fmt"
	"net/http"
	"net/http/cookiejar"
	"net/http/httptest"
	"os"
	"testing"
)

// fakeYii mimics CaptchaAction: ?refresh=1 -> JSON, otherwise the PNG.
func fakeYii(t *testing.T, hashes []int) (*httptest.Server, *int) {
	png, err := os.ReadFile("testdata/sample.png")
	if err != nil {
		t.Fatal(err)
	}
	refreshes := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("refresh") != "" {
			h := hashes[min(refreshes, len(hashes)-1)]
			refreshes++
			fmt.Fprintf(w, `{"hash1":%d,"hash2":%d,"url":"/site/captcha?v=abc"}`, h, h)
			return
		}
		w.Header().Set("Content-Type", "image/png")
		w.Write(png)
	}))
	t.Cleanup(srv.Close)
	return srv, &refreshes
}

func TestFetch(t *testing.T) {
	s, err := New()
	if err != nil {
		t.Fatal(err)
	}
	jar, _ := cookiejar.New(nil)
	client := &http.Client{Jar: jar}

	// first refresh gives a hash the image can't match -> retry -> libeg
	srv, refreshes := fakeYii(t, []int{Hash("zzzzz"), Hash("libeg")})
	code, err := s.Fetch(context.Background(), client, srv.URL+"/site/captcha", 3)
	if err != nil || code != "libeg" {
		t.Fatalf("Fetch = %q, %v; want libeg", code, err)
	}
	if *refreshes != 2 {
		t.Fatalf("refreshes = %d, want 2", *refreshes)
	}

	srv, _ = fakeYii(t, []int{Hash("zzzzz")})
	if _, err := s.Fetch(context.Background(), client, srv.URL+"/site/captcha", 2); err != ErrNoMatch {
		t.Fatalf("err = %v, want ErrNoMatch", err)
	}
}
