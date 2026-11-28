import pathlib
import threading
from uuid import uuid4

import httpx

BASE_URL = "https://obistest.manas.edu.kg"
OUT_DIR = pathlib.Path(__file__).parent / "dataset"

WORKERS = 10
CAPTCHAS_PER_WORKER = 200
IMAGES_PER_CAPTCHA = 3


def download_captcha(client: httpx.Client) -> bool:
    # refresh=1 regenerates the code in the session and returns its hash.
    response = client.get("/site/captcha?refresh=1")
    if not response.is_success:
        return False
    data = response.json()
    image_url = data["url"]
    version = image_url.split("?v=")[-1]

    images = []
    # Without refresh the same session code is re-rendered with new random
    # angles/sizes, so all these images share one code.
    for _ in range(IMAGES_PER_CAPTCHA):
        image_response = client.get(image_url)
        if image_response.is_success:
            images.append(image_response.content)
    if not images:
        return False

    captcha_dir = OUT_DIR / version
    images_dir = captcha_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for content in images:
        (images_dir / f"{uuid4().hex}.png").write_bytes(content)
    (captcha_dir / "hash.txt").write_text(str(data["hash1"]))
    return True


def run_worker(worker: int, n: int) -> None:
    # Each worker owns a client = its own cookies = its own PHP session.
    # A shared client makes workers overwrite each other's session code,
    # so images stop matching the hash.
    with httpx.Client(base_url=BASE_URL, timeout=30) as client:
        for i in range(n):
            try:
                ok = download_captcha(client)
            except (httpx.HTTPError, ValueError, KeyError) as e:
                ok = False
                print(f"Worker: {worker} | Captcha {i + 1} error: {e!r}")
            else:
                status = "downloaded" if ok else "failed"
                print(f"Worker: {worker} | Captcha {i + 1} {status}")


def main() -> None:
    threads = [
        threading.Thread(target=run_worker, args=(worker, CAPTCHAS_PER_WORKER))
        for worker in range(WORKERS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
