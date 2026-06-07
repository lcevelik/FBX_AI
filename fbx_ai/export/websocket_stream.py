"""
WebSocket Streaming — Real-time camera data streaming to Unreal/Unity.

Sends camera transforms via WebSocket for live viewport updates.
"""

import asyncio
import json
from typing import Optional

try:
    import websockets
except ImportError:
    websockets = None


async def stream_camera_data(
    keyframes: list[dict],
    host: str = "localhost",
    port: int = 8765,
    fps: float = 30.0,
    callback: Optional[callable] = None,
):
    """
    Stream camera data in real-time via WebSocket.
    
    Args:
        keyframes: List of camera keyframes
        host: WebSocket server host
        port: WebSocket server port
        fps: Playback framerate
        callback: Optional callback after each frame sent
    """
    if websockets is None:
        raise ImportError("websockets required. Install with: pip install websockets")
    
    async def handler(websocket, path=None):
        print(f"Client connected: {websocket.remote_address}")
        
        try:
            for kf in keyframes:
                message = {
                    "type": "camera_update",
                    "frame": kf["frame"],
                    "position": kf["position"],
                    "rotation": kf["rotation"],
                    "fov": kf["fov"],
                }
                
                await websocket.send(json.dumps(message))
                
                if callback:
                    callback(kf)
                
                await asyncio.sleep(1.0 / fps)
            
            # Send completion signal
            await websocket.send(json.dumps({"type": "stream_complete"}))
            
        except websockets.exceptions.ConnectionClosed:
            print("Client disconnected")
    
    print(f"Starting WebSocket server on ws://{host}:{port}")
    server = await websockets.serve(handler, host, port)
    await server.wait_closed()


def start_streaming_server(
    keyframes: list[dict],
    host: str = "localhost",
    port: int = 8765,
    fps: float = 30.0,
):
    """Start the WebSocket streaming server (blocking)."""
    asyncio.run(stream_camera_data(keyframes, host, port, fps))


async def send_camera_update(
    host: str,
    port: int,
    position: list[float],
    rotation: list[float],
    fov: float,
    frame: int = 0,
):
    """
    Send a single camera update to a connected client.
    
    Useful for real-time tracking data relay.
    """
    if websockets is None:
        raise ImportError("websockets required")
    
    uri = f"ws://{host}:{port}"
    async with websockets.connect(uri) as websocket:
        message = {
            "type": "camera_update",
            "frame": frame,
            "position": position,
            "rotation": rotation,
            "fov": fov,
        }
        await websocket.send(json.dumps(message))
