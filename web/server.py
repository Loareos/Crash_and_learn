from http.server import HTTPServer
from http.server import SimpleHTTPRequestHandler

PORT = 8080

print(f"Server running on http://localhost:{PORT}/web/index.html")

HTTPServer(
    ("0.0.0.0", PORT),
    SimpleHTTPRequestHandler
).serve_forever()