package yiicaptcha

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
)

// refreshResponse is the JSON returned by CaptchaAction for ?refresh=1.
type refreshResponse struct {
	Hash1 int    `json:"hash1"` // case-sensitive hash
	Hash2 int    `json:"hash2"` // hash of strtolower(code)
	URL   string `json:"url"`   // image URL with ?v=...
}

// Fetch obtains a fresh captcha for the session held by client and solves it.
//
// client MUST have a cookie jar: the code lives in the PHP session, so the
// refresh, the image and the later form submit must share cookies.
// captchaURL is the captcha action, e.g. "https://host/site/captcha".
// It retries up to attempts times when no candidate matches the hash
// (each attempt regenerates the code, so nothing wrong is ever submitted).
func (s *Solver) Fetch(ctx context.Context, client *http.Client, captchaURL string, attempts int) (string, error) {
	base, err := url.Parse(captchaURL)
	if err != nil {
		return "", err
	}
	for i := 0; i < max(1, attempts); i++ {
		code, err := s.fetchOnce(ctx, client, base)
		if errors.Is(err, ErrNoMatch) {
			continue
		}
		return code, err
	}
	return "", ErrNoMatch
}

func (s *Solver) fetchOnce(ctx context.Context, client *http.Client, base *url.URL) (string, error) {
	refresh := *base
	q := refresh.Query()
	q.Set("refresh", "1")
	refresh.RawQuery = q.Encode()

	body, err := get(ctx, client, refresh.String(), 64<<10)
	if err != nil {
		return "", err
	}
	var r refreshResponse
	if err := json.Unmarshal(body, &r); err != nil {
		return "", fmt.Errorf("yiicaptcha: refresh response: %w", err)
	}
	img, err := url.Parse(r.URL)
	if err != nil {
		return "", err
	}
	png, err := get(ctx, client, base.ResolveReference(img).String(), 1<<20)
	if err != nil {
		return "", err
	}
	// hash2 is what a case-insensitive validator (Yii2 default) checks;
	// for lowercase codes it equals hash1.
	return s.SolvePNG(png, r.Hash2)
}

func get(ctx context.Context, client *http.Client, u string, limit int64) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("yiicaptcha: GET %s: %s", u, resp.Status)
	}
	return io.ReadAll(io.LimitReader(resp.Body, limit))
}
