# serve_images.py
import http.server
import socketserver

class CORSHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()

    def log_message(self, format, *args):
        print(f"REQUEST: {args}")

import os
os.chdir(r"C:\Users\cedri\Documents\Prog\Insurance\LayoutLm\pages")
print("Serving images at http://localhost:8081")
with socketserver.TCPServer(("", 8081), CORSHandler) as httpd:
    httpd.serve_forever()