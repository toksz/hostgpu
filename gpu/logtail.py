#!/usr/bin/env python3
from http.server import BaseHTTPRequestHandler, HTTPServer
PATH="/home/ubuntu/comfyui/comfy2.log"
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            data=open(PATH,"rb").read()[-16384:]
        except Exception:
            data=b""
        self.send_response(200); self.send_header("Content-Type","text/plain; charset=utf-8"); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
    def log_message(self,*a): pass
HTTPServer(("127.0.0.1",8899),H).serve_forever()
