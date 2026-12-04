"""Bound request bodies before JSON parsing, including chunked requests."""
from starlette.responses import JSONResponse

MAX_BODY_BYTES = 2 * 1024 * 1024


class BodyLimitMiddleware:
    def __init__(self, app, max_bytes=MAX_BODY_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        async def reject():
            response = JSONResponse({"detail": "Request body exceeds size limit"}, status_code=413)
            await response(scope, receive, send)

        lengths = []
        for key, value in scope.get("headers", []):
            if key.lower() == b"content-length":
                try:
                    length = int(value)
                    if length < 0:
                        raise ValueError("Negative body length")
                    lengths.append(length)
                    if length > self.max_bytes:
                        await reject()
                        return
                except ValueError:
                    response = JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
                    await response(scope, receive, send)
                    return

        if len(set(lengths)) > 1:
            response = JSONResponse({"detail": "Conflicting Content-Length"}, status_code=400)
            await response(scope, receive, send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                await reject()
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
