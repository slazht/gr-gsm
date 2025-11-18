# Menerima upd paket dari gsgsm_scanner kemudian mengirim menggunakan websocket ke broser untuk membuat spectrum di web 
import asyncio
import websockets
import socket
import numpy as np
import threading
import queue

# === Konfigurasi ===
UDP_IP = "127.0.0.1"
UDP_PORT = 5001          # Port UDP tempat GNU Radio kirim IQ
WEBSOCKET_PORT = 8766    # Port WebSocket untuk browser
FFT_SIZE = 1024          # Ukuran FFT (harus <= jumlah IQ per paket)
BUFFER_SIZE = 65536      # Ukuran buffer UDP

# Antrian untuk komunikasi antar thread
fft_queue = queue.Queue(maxsize=10)

# === Thread: Terima IQ dari UDP dan hitung FFT ===
def udp_fft_worker():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    print(f"[UDP] Menunggu IQ di {UDP_IP}:{UDP_PORT}...")

    buffer = bytearray()
    while True:
        data, _ = sock.recvfrom(BUFFER_SIZE)
        buffer.extend(data)

        # Cukup sampel untuk FFT?
        num_samples = len(buffer) // 8  # complex64 = 8 byte
        
        if num_samples >= FFT_SIZE:
            #print(num_samples)
            # Ambil cukup sampel
            raw_iq = buffer[:FFT_SIZE * 8]
            buffer = buffer[FFT_SIZE * 8:]  # sisanya disimpan
            #print(raw_iq)
            # Konversi ke complex64
            iq = np.frombuffer(raw_iq, dtype=np.complex64)

            # Hitung FFT
            fft_result = np.fft.fftshift(np.fft.fft(iq))
            mag = np.abs(fft_result)

            # Konversi ke dB dan normalisasi ke [0, 1]
            mag_db = 20 * np.log10(mag + 1e-10)
            mag_norm = (mag_db - mag_db.min()) / (mag_db.max() - mag_db.min() + 1e-6)
            mag_norm = np.clip(mag_norm, 0, 1).astype(np.float32)

            # Kirim ke antrian (untuk WebSocket)
            try:
                fft_queue.put_nowait(mag_norm.tobytes())
            except queue.Full:
                pass  # Skip jika antrian penuh

# === WebSocket Handler ===
connected_clients = set()

async def ws_handler(websocket):
    connected_clients.add(websocket)
    print(f"[WS] Client terhubung. Total: {len(connected_clients)}")
    try:
        await websocket.wait_closed()
    finally:
        connected_clients.discard(websocket)

# === Broadcast FFT ke semua client ===
async def broadcast_fft():
    while True:
        try:
            # Ambil data FFT dari antrian (blocking)
            fft_data = await asyncio.get_event_loop().run_in_executor(None, fft_queue.get)
            if connected_clients:
                # Kirim ke semua client
                await asyncio.gather(
                    *[ws.send(fft_data) for ws in connected_clients],
                    return_exceptions=True
                )
        except Exception as e:
            print(f"[Error] Broadcast: {e}")

# === Main ===
async def main():
    # Jalankan UDP+FFT di thread terpisah
    thread = threading.Thread(target=udp_fft_worker, daemon=True)
    thread.start()

    # Jalankan WebSocket server
    server = await websockets.serve(ws_handler, "0.0.0.0", WEBSOCKET_PORT)
    print(f"[WS] Server berjalan di ws://0.0.0.0:{WEBSOCKET_PORT}")
    print("Buka spectrum.html di browser!")

    # Mulai broadcast
    await broadcast_fft()

if __name__ == "__main__":
    asyncio.run(main())