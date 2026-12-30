"""A small shop service. With PRELOAD_CATALOG=true it loads all products at the start, and needs too much memory."""

import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

PRODUCTS = 480_000
CATALOG = []


def product(number: int) -> dict[str, str]:
    return {"sku": f"SKU-{number:06d}", "description": f"Product {number} " * 20}


class Checkout(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok\n")

    def log_message(self, *args: object) -> None:
        pass


print(f"INFO starting checkout-api {os.environ['VERSION']}")
if os.environ.get("PRELOAD_CATALOG") == "true":
    print(f"INFO loading all {PRODUCTS} products")
    for number in range(PRODUCTS):
        CATALOG.append(product(number))
        if len(CATALOG) % 20_000 == 0:
            print(f"INFO loaded {len(CATALOG)} of {PRODUCTS} products")
            time.sleep(0.2)  # Gives the log time to be read before the container is killed.
print("INFO ready on port 8080")
HTTPServer(("", 8080), Checkout).serve_forever()
