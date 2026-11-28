# yiicaptcha

Go-пакет для автоматического решения капчи Yii2 (`yii\captcha\CaptchaAction`) на OBIS.

- Распознаёт картинки **120×46**, код из **5–6 строчных латинских букв** (`a–z`).
- Внутри маленькая свёрточная сеть (CNN + CTC, 94 тыс. параметров), веса **378 КБ** встроены в бинарник через `go:embed`.
- **Только стандартная библиотека Go**, без cgo, внешних сервисов и системных библиотек.
- **~2 мс** на капчу на одном ядре Apple M1 (декодирование PNG, сеть и выбор ответа).
- Ответ проверяется по **хешу Yii2**, который сервер отдаёт клиенту. Если ответ не сходится с хешем, пакет его не возвращает, и на сервер не уходит заведомо неверный ответ.

| Метрика (3600 настоящих картинок, не участвовавших в обучении) | Значение |
|---|---|
| Ответ сети сразу совпал с хешем | 99.3% |
| Ответ найден с учётом хеша | 100% |
| Все 3 картинки одного кода распознаны одинаково | 1200 из 1200 кодов |

---

## Содержание

1. [Как это работает](#как-это-работает)
2. [Установка](#установка)
3. [Быстрый старт](#быстрый-старт)
4. [API](#api)
5. [Где взять хеш](#где-взять-хеш)
6. [Полный пример: вход с капчей](#полный-пример-вход-с-капчей)
7. [Ошибки и повторы](#ошибки-и-повторы)
8. [Конкурентность и производительность](#конкурентность-и-производительность)
9. [Тесты, бенчмарки и замер точности](#тесты-бенчмарки-и-замер-точности)
10. [Переобучение модели](#переобучение-модели)
11. [Ограничения](#ограничения)

---

## Как это работает

### Как сервер выдаёт капчу

Yii2 хранит код капчи в **PHP-сессии**. Механика такая:

| Запрос | Что делает сервер |
|---|---|
| `GET /site/captcha?refresh=1` | Генерирует **новый** код, сохраняет его в сессии и возвращает JSON `{"hash1": ..., "hash2": ..., "url": "/site/captcha?v=..."}`. |
| `GET /site/captcha?v=...` | Рисует картинку с **текущим** кодом сессии. Каждый запрос даёт новый рисунок: другие углы и размеры букв, но тот же код. |
| `POST` формы | Сравнивает введённый код с кодом в сессии. После `testLimit` неудачных попыток (по умолчанию 3) код меняется. |

Все запросы одного решения (refresh → картинка → отправка формы) должны идти **в одной сессии**, то есть через один `http.Client` с cookie jar.

### Хеш

Для проверки на стороне браузера Yii2 отдаёт хеш кода:

```
hash = Σ ord(code[i]) << i
```

`hash1` считается от кода как есть, `hash2` — от `strtolower(code)`. Для строчных кодов они совпадают. Восстановить код по хешу нельзя: одному хешу соответствуют тысячи строк. Но он даёт две вещи:

- **длину кода:** у 5-буквенных кодов хеш лежит в диапазоне 3007–3782, у 6-буквенных — в 6111–7686, диапазоны не пересекаются;
- **проверку ответа:** случайная ошибка распознавания почти никогда не даёт тот же хеш.

### Конвейер `Solve`

```
PNG ──► оттенки серого (как PIL "L") ──► CNN ──► вероятности 30 × 27
                                                        │
              ┌─────────────────────────────────────────┘
              ▼
  самый вероятный ответ сети сходится с хешем? ──да──► ответ (~99% случаев)
              │ нет
              ▼
  перебор вариантов (CTC prefix beam search) с условиями:
    • длина = длина из хеша
    • ветка отбрасывается, если оставшимися буквами хеш уже не набрать
              │
              ├── есть вариант с нужным хешем ──► самый вероятный из них
              └── нет ──► ErrNoMatch (запросите новую капчу)
```

**Сеть:** 5 свёрточных слоёв с ReLU и max-pool, затем свёртка 1×1 на 27 классов («пусто» и буквы `a–z`) в 30 позициях по ширине. Обучена на синтетике, сгенерированной оригинальным PHP-кодом Yii2 с тем же шрифтом (`SpicyRice.ttf`), и дообучена на настоящих капчах. Подробности в разделе [Переобучение модели](#переобучение-модели).

---

## Установка

Модуль лежит в приватном репозитории, поэтому Go нужно сказать, что его не надо искать в публичном прокси и базе контрольных сумм:

```bash
go env -w GOPRIVATE=github.com/usbtypec1/*
```

Git должен иметь доступ к репозиторию. Например, через `gh auth login` и `gh auth setup-git`, через SSH-ключ или через токен в `~/.netrc`.

Подключение конкретной версии:

```bash
go get github.com/usbtypec1/obis-kraken@v0.1.0
```

```go
import "github.com/usbtypec1/obis-kraken/yiicaptcha"
```

Нужен Go **1.24+**. Веса модели (`weights.bin`) встроены в пакет через `go:embed`, отдельно их поставлять не нужно.

### Версионирование

Используется [SemVer](https://semver.org/lang/ru/), версии — git-теги `vX.Y.Z`:

| Изменение | Версия |
|---|---|
| Новые веса модели без смены API, исправления | патч: `v0.1.0` → `v0.1.1` |
| Новые функции или опции, совместимые с прошлым API | минорная: `v0.1.x` → `v0.2.0` |
| Несовместимые изменения API | до `v1` — минорная; после `v1` — новая мажорная версия с суффиксом `/v2` в пути модуля |

Выпуск версии:

```bash
go test ./...
git tag -a v0.1.1 -m "v0.1.1: retrained model"
git push origin v0.1.1
```

Обновление в проекте-потребителе: `go get github.com/usbtypec1/obis-kraken@latest`. Список изменений — в [CHANGELOG.md](../CHANGELOG.md).

---

## Быстрый старт

```go
package main

import (
	"context"
	"log"
	"net/http"
	"net/http/cookiejar"
	"time"

	"github.com/usbtypec1/obis-kraken/yiicaptcha"
)

func main() {
	solver, err := yiicaptcha.New() // один раз на всё приложение
	if err != nil {
		log.Fatal(err)
	}

	jar, _ := cookiejar.New(nil)
	client := &http.Client{Jar: jar, Timeout: 15 * time.Second}

	code, err := solver.Fetch(context.Background(), client,
		"https://obistest.manas.edu.kg/site/captcha", 3)
	if err != nil {
		log.Fatal(err)
	}
	log.Println("captcha:", code)
	// дальше отправьте форму ЭТИМ ЖЕ client, иначе сессия будет другой
}
```

---

## API

### `func New() (*Solver, error)`

Загружает встроенные веса и проверяет их формат. Создавайте **один** `Solver` на приложение: загрузка выполняется один раз, а решения можно запускать из любого числа горутин.

### `type Solver`

```go
type Solver struct {
	BeamWidth int // ширина перебора вариантов, по умолчанию 32
}
```

`BeamWidth` влияет только на редкие случаи, когда самый вероятный ответ сети не сошёлся с хешем. Больше — чуть надёжнее и медленнее. Значения 16–64 разумны. Менять поле нужно **до** начала параллельного использования.

### `func (s *Solver) Fetch(ctx context.Context, client *http.Client, captchaURL string, attempts int) (string, error)`

Высокоуровневый метод. Делает всё сам:

1. `GET captchaURL?refresh=1` → новый код в сессии, `hash2` и URL картинки;
2. `GET <url картинки>` → PNG;
3. `SolvePNG(png, hash2)`;
4. при `ErrNoMatch` повторяет с шага 1, всего до `attempts` попыток.

Параметры:

| Параметр | Описание |
|---|---|
| `ctx` | Отмена и таймауты всех HTTP-запросов. |
| `client` | **Обязательно с cookie jar.** Через этот же клиент потом отправляется форма. |
| `captchaURL` | Абсолютный URL действия капчи, например `https://host/site/captcha`. Относительный `url` из JSON разрешается относительно него. |
| `attempts` | Максимум попыток с новой капчей. Значения < 1 считаются как 1. Хватает 3. |

Возвращает код или ошибку: сетевую, HTTP со статусом не 200, ошибку разбора JSON или PNG, `ErrNoMatch`, если все попытки исчерпаны. Тело JSON читается не больше 64 КБ, картинки — не больше 1 МБ.

> ⚠️ `Fetch` **генерирует новую капчу**. Если страница с формой уже показала свою картинку, после `Fetch` она устареет. Это нормально: сервер проверяет код из сессии, а он теперь тот, что решил `Fetch`.

### `func (s *Solver) SolvePNG(data []byte, hash int) (string, error)`

Декодирует PNG и решает его. Используйте, если картинку и хеш вы получаете сами (см. [Где взять хеш](#где-взять-хеш)).

- `hash` — хеш со страницы или из `?refresh=1` (`hash2`).
- `hash == yiicaptcha.NoHash` (−1) — без проверки: возвращается самый вероятный ответ сети. Точность ~99.3%, длина не гарантируется.

### `func (s *Solver) Solve(img image.Image, hash int) (string, error)`

То же для уже декодированного изображения. Размер должен быть ровно `Width × Height` (120×46), иначе вернётся ошибка. `*image.RGBA` и `*image.NRGBA` обрабатываются по быстрому пути, остальные типы — через `img.At`.

### `func Hash(code string) int`

Хеш Yii2 (`generateValidationHash`). Пригодится в тестах и для проверки своих ответов:

```go
yiicaptcha.Hash("libeg") // 3166
```

### Константы и ошибки

```go
const Width, Height = 120, 46 // размер, на который обучена модель
const NoHash = -1             // решать без проверки по хешу
var ErrNoMatch                // ни один вариант не сошёлся с хешем
```

Также возможны ошибки с префиксом `yiicaptcha:`:

| Текст | Причина |
|---|---|
| `decode: ...` | Данные не PNG. Например, сервер вернул HTML с ошибкой вместо картинки. |
| `image is WxH, want 120x46` | Другой размер картинки: изменилась настройка капчи на сервере. |
| `hash N is not a 5-6 letter code` | Хеш вне допустимых диапазонов: не тот хеш или изменилась длина кода. |
| `GET ...: 403 Forbidden` и т.п. | HTTP-ошибка в `Fetch`. |

---

## Где взять хеш

Есть два источника, выбирайте по сценарию.

### 1. JSON из `?refresh=1` (рекомендуется, так работает `Fetch`)

```http
GET /site/captcha?refresh=1
→ {"hash1":3166,"hash2":3166,"url":"/site/captcha?v=6b0a92801e5098.14018859"}
```

Используйте `hash2`: валидатор Yii2 по умолчанию нечувствителен к регистру и сравнивает с ним. Этот способ не зависит от вёрстки страницы.

### 2. Inline-JS страницы с формой

Если у формы включена клиентская валидация, ActiveForm вставляет в страницу примерно такое:

```js
jQuery('#w0').yiiActiveForm([{
  "id": "loginform-verifycode", "name": "verifyCode",
  ...
  "validate": function (attribute, value, messages, deferred, $form) {
    yii.validation.captcha(value, messages, {"hash":3166,"hashKey":"yiiCaptcha/site/captcha","caseSensitive":false, ...});
  }
}], []);
```

Хеш можно вытащить регулярным выражением:

```go
var hashRe = regexp.MustCompile(`yii\.validation\.captcha\([^)]*"hash":(\d+)`)

m := hashRe.FindSubmatch(html)
if m == nil { /* клиентская валидация выключена — используйте ?refresh=1 */ }
hash, _ := strconv.Atoi(string(m[1]))
```

Картинку берите по `src` тега `<img id="...-verifycode-image">` **тем же клиентом**. Так вы решите ту капчу, которая уже показана, без лишнего запроса `refresh`.

---

## Полный пример: вход с капчей

### Форма входа OBIS

Проверено по `https://obistest.manas.edu.kg/site/login` 28.11.2026:

| Что | Значение |
|---|---|
| Форма | `<form id="w0" action="/site/login" method="post">` |
| CSRF | скрытое поле `_csrf`; то же значение в `<meta name="csrf-token" content="...">` |
| Логин (студенческий номер) | `LoginForm[username]` |
| Пароль | `LoginForm[password_hash]`. Несмотря на название, отправляется **открытым текстом**: JS страницы пароль не хеширует. |
| Капча | `LoginForm[verifyCode]`, `maxlength="6"` |
| Картинка капчи | `<img id="loginform-verifycode-image" src="/site/captcha?v=...">`, 120×46 |
| Хеш капчи | inline-JS: `yii.validation.captcha(..., {"hash":3505, ..., "caseSensitive":false})` |
| Кнопка | `<button type="submit" name="login-button">` (без `value`) |

На этой странице есть и хеш, и картинка, поэтому лишний `?refresh=1` не нужен: решается та капча, которую показала страница. `Fetch` остаётся запасным вариантом, если хеш со страницы не найден или капча не сошлась.

Живая проверка (5 сессий: страница → хеш из JS → картинка → `SolvePNG`) дала 5 ответов из 5, все с совпавшим хешем.

### Код

```go
package obis

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/cookiejar"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/usbtypec1/obis-kraken/yiicaptcha"
)

const base = "https://obistest.manas.edu.kg"

var (
	csrfRe    = regexp.MustCompile(`<meta name="csrf-token" content="([^"]+)"`)
	capHashRe = regexp.MustCompile(`yii\.validation\.captcha\([^)]*"hash":(\d+)`)
	capImgRe  = regexp.MustCompile(`id="loginform-verifycode-image" src="([^"]+)"`)
	// Bootstrap 5 ActiveForm помечает поле с серверной ошибкой классом is-invalid.
	capErrRe = regexp.MustCompile(`id="loginform-verifycode" class="[^"]*\bis-invalid\b`)
)

var ErrBadCredentials = errors.New("obis: wrong username or password")

type Client struct {
	http   *http.Client
	solver *yiicaptcha.Solver
}

func New(solver *yiicaptcha.Solver) *Client {
	jar, _ := cookiejar.New(nil)
	return &Client{
		http:   &http.Client{Jar: jar, Timeout: 20 * time.Second},
		solver: solver,
	}
}

func (c *Client) Login(ctx context.Context, user, pass string) error {
	for attempt := 1; attempt <= 3; attempt++ {
		// 1. страница формы: cookie сессии, CSRF, хеш и картинка капчи
		page, _, err := c.get(ctx, base+"/site/login")
		if err != nil {
			return err
		}
		csrf := csrfRe.FindSubmatch(page)
		if csrf == nil {
			return errors.New("obis: csrf token not found")
		}

		// 2. капча в той же сессии
		code, err := c.solveFromPage(ctx, page)
		if err != nil { // хеша нет на странице или ответ не сошёлся — новая капча
			code, err = c.solver.Fetch(ctx, c.http, base+"/site/captcha", 3)
		}
		if err != nil {
			return fmt.Errorf("obis: captcha: %w", err)
		}

		// 3. отправка формы
		form := url.Values{
			"_csrf":                    {string(csrf[1])},
			"LoginForm[username]":      {user},
			"LoginForm[password_hash]": {pass}, // открытый пароль, имя поля такое на сайте
			"LoginForm[verifyCode]":    {code},
			"login-button":             {""},
		}
		body, finalURL, err := c.post(ctx, base+"/site/login", form)
		if err != nil {
			return err
		}

		// 4. результат: при успехе Yii делает редирект со /site/login,
		//    при ошибке заново отдаёт форму с подсвеченными полями
		if finalURL.Path != "/site/login" {
			return nil
		}
		if capErrRe.Match(body) {
			continue // капчу не приняли (крайне редко) — пробуем ещё раз
		}
		return ErrBadCredentials // не повторяем, чтобы не заблокировать аккаунт
	}
	return errors.New("obis: captcha rejected 3 times")
}

func (c *Client) solveFromPage(ctx context.Context, page []byte) (string, error) {
	hm, im := capHashRe.FindSubmatch(page), capImgRe.FindSubmatch(page)
	if hm == nil || im == nil {
		return "", errors.New("captcha hash or image not found on page")
	}
	hash, err := strconv.Atoi(string(hm[1]))
	if err != nil {
		return "", err
	}
	png, _, err := c.get(ctx, base+string(im[1]))
	if err != nil {
		return "", err
	}
	return c.solver.SolvePNG(png, hash)
}

func (c *Client) get(ctx context.Context, u string) ([]byte, *url.URL, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, nil, err
	}
	return c.do(req)
}

func (c *Client) post(ctx context.Context, u string, form url.Values) ([]byte, *url.URL, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u, strings.NewReader(form.Encode()))
	if err != nil {
		return nil, nil, err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	return c.do(req)
}

// do выполняет запрос (редиректы клиент проходит сам) и возвращает тело
// и URL последнего ответа.
func (c *Client) do(req *http.Request) ([]byte, *url.URL, error) {
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, nil, fmt.Errorf("obis: %s %s: %s", req.Method, req.URL, resp.Status)
	}
	body, err := io.ReadAll(resp.Body)
	return body, resp.Request.URL, err
}
```

> ⚠️ Без учётных данных проверена только **страница формы и решение капчи**. Как сервер отвечает на сам POST, не проверялось: редирект при успехе и класс `is-invalid` у поля капчи при её ошибке — стандартное поведение Yii2 + Bootstrap 5. Убедитесь на настоящем входе и при необходимости поправьте шаг 4.

---

## Ошибки и повторы

| Ситуация | Что делать |
|---|---|
| `ErrNoMatch` из `SolvePNG`/`Solve` | Запросить новую капчу (`?refresh=1`) и решить её. **Не отправлять** форму с угаданным кодом. |
| `ErrNoMatch` из `Fetch` | Все `attempts` попыток не сошлись. Это крайне маловероятно; скорее изменилась капча на сервере (см. [Ограничения](#ограничения)). |
| Сервер отклонил код, хотя хеш совпал | Теоретически возможно: другая строка с тем же хешем. На проверочных данных такого не было. Просто повторите вход. |
| `image is WxH, want 120x46` или `hash ... is not a 5-6 letter code` | Изменились настройки капчи. Нужно [переобучение](#переобучение-модели). |

Пакет сам не делает паузы между повторами и не ограничивает частоту запросов. Если парсер работает в несколько потоков, ограничивайте нагрузку на сервер на своей стороне.

---

## Конкурентность и производительность

- `*Solver` **потокобезопасен**: веса только читаются, а буферы (~1.2 МБ на одно параллельное решение) берутся из `sync.Pool` и переиспользуются.
- Распознавание идёт на одном ядре; параллельные решения масштабируются по ядрам.
- Если ответ сети сразу сходится с хешем (99%+ случаев), `SolvePNG` делает ~54 выделения памяти (~110 КБ), почти все — на декодирование PNG.

Бенчмарки (Apple M1, `go test -bench .`):

| Бенчмарк | Время |
|---|---|
| `BenchmarkForward` (только сеть) | ~1.96 мс |
| `BenchmarkSolvePNG` (PNG → ответ) | ~2.05 мс |

Сеть занимает ~9.7 млн умножений-сложений на капчу. Свёртки устроены как im2col и умножение матриц блоками 4×8 с аккумуляторами в регистрах (`gemm.go`). Простая эталонная свёртка `conv2d` оставлена для тестов.

---

## Тесты, бенчмарки и замер точности

```bash
cd yiicaptcha
go test .                         # юнит-тесты (хеш, длина, GEMM = conv2d, Fetch с фейковым сервером, sample.png)
go test -run '^$' -bench . .      # бенчмарки
```

| Тест | Что проверяет |
|---|---|
| `TestHash`, `TestLengthFromHash` | Формула хеша Yii2 и границы длин. |
| `TestSolveSample` | Настоящая капча `testdata/sample.png` распознаётся как `libeg`. |
| `TestGemmMatchesConv2d` | Быстрая свёртка совпадает с эталонной на всех слоях. |
| `TestFetch` | `Fetch` против фейкового Yii-сервера: повтор при несовпавшем хеше и `ErrNoMatch`. |
| `TestParity` | Совпадение выходов Go и PyTorch. Запускается, только если задана переменная `YCAP_PARITY` (JSON, выгруженный из PyTorch). |

Замер точности на настоящих капчах из `dataset/` (их собирает `download_captchas.py`):

```bash
go run ./cmd/eval -dir dataset -holdout   # только отложенные коды (каждый 5-й, в обучении не участвовали)
go run ./cmd/eval -dir dataset            # все
```

Пример вывода:

```
images:             3600
greedy hash match:  3575/3600 (99.31%)   ← ответ сети сразу совпал с хешем
beam+hash solved:   3600/3600 (100.00%)  ← ответ найден с учётом хеша
no match (refresh): 0/3600 (0.00%)       ← пришлось бы запросить новую капчу
groups consistent:  1200/1200 (100.00%)  ← все рендеры кода дали один ответ
avg solve time:     2.2ms
```

Строка `groups consistent` нужна потому, что настоящих ответов в датасете нет, есть только хеши. Если три разных рендера одного кода решены одинаково и с совпадающим хешем, ответ почти наверняка верный.

---

## Переобучение модели

Понадобится, если на сервере изменят настройки капчи: размер, цвета, шрифт, длину или алфавит. Время на M1 — ~30–40 минут.

Нужны Docker, `uv` и Go. Все команды выполняются из корня репозитория.

### 1. Свежие настоящие капчи (для проверки и дообучения)

```bash
uv run download_captchas.py      # → dataset/<version>/{hash.txt, images/*.png}
```

У каждого потока своя сессия, поэтому картинки гарантированно соответствуют `hash.txt`. Объём задаётся константами в начале скрипта.

### 2. Синтетика

`synth/gen.php` повторяет `CaptchaAction::renderImageByGD` из Yii2. Если настройки на сервере поменялись, поправьте константы `WIDTH`, `HEIGHT`, `PADDING`, `OFFSET`, `FORE`, `BACK` и генерацию кода в конце файла.

```bash
docker build -t yii-captcha-gen synth
docker run --rm -v "$PWD/synth":/w -w /w yii-captcha-gen \
  sh -c 'for i in 0 1 2 3 4 5 6 7; do php gen.php out_train/p$i 40000 & done; wait'
# 320 000 картинок вида <код>_<n>.png, ~3 минуты
```

### 3. Упаковка

```bash
uv run python train/pack.py synth   # → train/synth.npz (~1.8 ГБ)
uv run python train/pack.py real    # → train/real.npz
```

### 4. Обучение на синтетике

```bash
uv run python train/train.py --epochs 8 --out train/model_synth.pt   # ~20 мин на M1 (MPS)
```

После каждой эпохи выводятся точность на синтетике и доля отложенных настоящих картинок, где ответ сети сразу совпал с хешем.

### 5. Дообучение на настоящих капчах (псевдометки)

```bash
uv run python train/export.py train/model_synth.pt yiicaptcha/weights.bin
go run ./cmd/eval -dir dataset -labels train/labels.tsv     # ответы, подтверждённые хешем и совпадением рендеров
uv run python train/pseudo.py train/labels.tsv train/pseudo.npz   # без отложенных кодов (каждый 5-й)
uv run python train/train.py --epochs 3 --lr 1e-3 \
  --init train/model_synth.pt --pseudo train/pseudo.npz --out train/model_ft.pt
```

### 6. Экспорт и проверка

```bash
uv run python train/export.py train/model_ft.pt yiicaptcha/weights.bin
go run ./cmd/eval -dir dataset -holdout
(cd yiicaptcha && go test .)
```

Затем удалите `synth/out_train/` и `train/*.npz`: это несколько гигабайт.

### Если меняется архитектура сети

Архитектура описана в двух местах, и они должны совпадать:

- `train/model.py`, класс `Net`;
- `yiicaptcha/net.go`: `specs` (паддинги, ReLU, пулинги), `Height`, `Width`, `steps`, `numClasses`, `bufSize`. В `gemm.go` — `colSize`.

`loadNet` сверяет размеры слоёв из `weights.bin` с этими константами и откажется загружать несовпадающие веса. Чтобы проверить, что Go считает так же, как PyTorch, выгрузите log-softmax нескольких картинок в JSON (`[{"file": "...", "lp": [[...]]}]`, пути относительно корня репозитория) и запустите `YCAP_PARITY=path.json go test -run Parity .`.

### Формат `weights.bin`

Little-endian:

```
"YCAP" | uint32 nLayers
для каждой свёртки: uint32 OC, IC, KH, KW | float32 W[OC·IC·KH·KW] | float32 B[OC]
```

BatchNorm уже вмержен в веса свёрток (`train/export.py`).

---

## Ограничения

- Пакет рассчитан на капчу **с текущими настройками** OBIS: 120×46, шрифт SpicyRice, цвет `#2040A0` на белом, буквы `a–z`, длина 5–6. При других настройках нужно переобучение.
- Без хеша (`NoHash`) пакет не может отличить верный ответ от ошибки (~0.7% ошибок). По возможности всегда передавайте хеш.
- Код живёт в сессии. Капча, решённая в одной сессии, не подойдёт для формы, отправленной из другой.
