// Command eval measures the solver on real captchas downloaded by
// download_captchas.py: dataset/<version>/{hash.txt,images/*.png}.
//
//	go run ./cmd/eval -dir dataset
package main

import (
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/usbtypec1/obis-kraken/yiicaptcha"
)

func main() {
	dir := flag.String("dir", "dataset", "dataset directory")
	labels := flag.String("labels", "", "write hash-verified labels of consistent groups (group index, code) as TSV")
	holdout := flag.Bool("holdout", false, "evaluate only held-out groups (index % 5 == 0, never pseudo-labeled)")
	flag.Parse()

	s, err := yiicaptcha.New()
	if err != nil {
		log.Fatal(err)
	}
	groups, err := filepath.Glob(filepath.Join(*dir, "*"))
	if err != nil {
		log.Fatal(err)
	}

	var lab *os.File
	if *labels != "" {
		if lab, err = os.Create(*labels); err != nil {
			log.Fatal(err)
		}
		defer lab.Close()
	}
	var (
		images, matched, greedyOK, noMatch int
		groupsAll, groupsConsistent        int
		elapsed                            time.Duration
	)
	for gi, g := range groups {
		if *holdout && gi%5 != 0 {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(g, "hash.txt"))
		if err != nil {
			continue
		}
		hash, err := strconv.Atoi(strings.TrimSpace(string(raw)))
		if err != nil {
			log.Fatalf("%s: %v", g, err)
		}
		files, _ := filepath.Glob(filepath.Join(g, "images", "*.png"))
		answers := map[string]bool{}
		solved := 0
		groupsAll++
		for _, f := range files {
			data, err := os.ReadFile(f)
			if err != nil {
				log.Fatal(err)
			}
			images++
			t0 := time.Now()
			ans, err := s.SolvePNG(data, hash)
			elapsed += time.Since(t0)
			switch {
			case errors.Is(err, yiicaptcha.ErrNoMatch):
				noMatch++
			case err != nil:
				log.Fatalf("%s: %v", f, err)
			default:
				matched++
				solved++
				answers[ans] = true
			}
			if g, _ := s.SolvePNG(data, yiicaptcha.NoHash); yiicaptcha.Hash(g) == hash {
				greedyOK++
			}
		}
		// all renders of one code must decode to the same string
		if len(answers) == 1 && solved == len(files) {
			groupsConsistent++
			for a := range answers {
				if lab != nil {
					fmt.Fprintf(lab, "%d\t%s\n", gi, a)
				}
			}
		}
	}
	pct := func(a, b int) string { return fmt.Sprintf("%d/%d (%.2f%%)", a, b, 100*float64(a)/float64(b)) }
	fmt.Println("images:            ", images)
	fmt.Println("greedy hash match: ", pct(greedyOK, images))
	fmt.Println("beam+hash solved:  ", pct(matched, images))
	fmt.Println("no match (refresh):", pct(noMatch, images))
	fmt.Println("groups consistent: ", pct(groupsConsistent, groupsAll))
	fmt.Println("avg solve time:    ", elapsed/time.Duration(images), "(decode PNG + CNN + beam)")
}
