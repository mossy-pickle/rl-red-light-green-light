"""Write frames to an H.264 mp4 through ffmpeg (from imageio-ffmpeg) and mux audio."""

import subprocess

import numpy as np


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


class VideoWriter:
    def __init__(self, path, w=1920, h=1080, fps=30, crf=18, preset="medium"):
        self.path, self.w, self.h = path, w, h
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.frames = 0

    def write(self, img):
        img = np.ascontiguousarray(img, np.uint8)
        assert img.shape == (self.h, self.w, 3), img.shape
        self.p.stdin.write(img.tobytes())
        self.frames += 1

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def mux(video, audio, out):
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", video, "-i", audio,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out], check=True)


def to_gif(video, out, fps=10, width=480, speed=1.0):
    """Compact GIF copy of an MP4 (speed > 1 plays it faster)."""
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", video, "-vf",
                    f"setpts=PTS/{speed},fps={fps},scale={width}:-1:flags=lanczos,split[s0][s1];"
                    f"[s0]palettegen=max_colors=96:stats_mode=diff[p];"
                    f"[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    out], check=True)
