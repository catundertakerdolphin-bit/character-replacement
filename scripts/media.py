"""Frame-accurate PNG round trips for short SDR video with an optional audio stream."""
import json
import subprocess
from fractions import Fraction


def timeline(path):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=time_base,duration_ts,start_pts,color_transfer,color_space:frame=best_effort_timestamp,duration",
        "-of", "json", str(path)]))
    if not info.get("streams") or not info.get("frames"):
        raise ValueError("No decodable video")
    stream, frames = info["streams"][0], info["frames"]
    if stream.get("color_transfer") in ("smpte2084", "arib-std-b67"):
        raise ValueError("Convert the source to SDR before compositing")
    tick = Fraction(stream["time_base"])
    pts = [int(f["best_effort_timestamp"]) for f in frames]
    durations = [b-a for a, b in zip(pts, pts[1:])]
    last = int(stream.get("duration_ts", 0)) + int(stream.get("start_pts", pts[0])) - pts[-1]
    if last <= 0:
        last = int(frames[-1].get("duration", 0)) or (durations[-1] if durations else 1)
    durations.append(last)
    if min(durations) <= 0:
        raise ValueError("Expected strictly increasing frame timestamps")
    return {"bt709": stream.get("color_space") == "bt709", "scale": tick.denominator, "ticks": [t*tick.numerator for t in durations],
            "start": float(pts[0]*tick), "times": [float((p-pts[0])*tick) for p in pts]}


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, args)], check=True)


def extract(video, root, meta):
    ffmpeg("-i", video, "-map", "0:v:0", "-fps_mode", "passthrough", "-start_number", 0,
           "-compression_level", 1, root / "source" / "%06d.png")
    if len(list((root / "source").glob("*.png"))) != len(meta["ticks"]):
        raise ValueError("Frame count mismatch after decoding")


def export(video, root, meta):
    scale, ticks = meta["scale"], meta["ticks"]
    # Use generated, relative names only. Round absolute times, not each interval.
    manifest = root / "timing.ffconcat"
    with manifest.open("w") as f:
        f.write("ffconcat version 1.0\n")
        total = 0
        for i, d in enumerate(ticks):
            us = round((total+d)*1e6/scale) - round(total*1e6/scale)
            f.write(f"file 'frames/{i:06d}.png'\noption framerate {scale}\nduration {us}us\n")
            total += d
    dest = root / "result.mp4"
    # Align the original sound relative to the first displayed video frame.
    filters = "pad=ceil(iw/2)*2:ceil(ih/2)*2,setsar=1"
    if meta.get("bt709"):
        filters += ",scale=out_color_matrix=bt709:out_range=tv"
    args = ["-copyts", "-f", "concat", "-safe", 0, "-i", manifest,
            "-itsoffset", f"{-meta['start']:.9f}", "-i", video,
            "-map", "0:v:0", "-map", "1:a:0?", "-map_metadata", -1, "-map_chapters", -1,
            "-vf", filters, "-c:v", "libx264",
            "-crf", 16, "-pix_fmt", "yuv420p", "-bf", 0, "-fps_mode", "passthrough",
            "-enc_time_base:v", f"1:{scale}", "-video_track_timescale", scale,
            "-bsf:v", f"setts=duration=if(eq(N\\,{len(ticks)-1})\\,{ticks[-1]}\\,DURATION)",
            "-movie_timescale", "1000000", "-movflags", "+faststart"]
    if meta.get("bt709"):
        args.extend(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])
    tracks = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,profile", "-of", "json", str(video)]))["streams"]
    if tracks:
        # HE-AAC MOV sources can use a half-rate edit clock. Decode these before muxing.
        if tracks[0]["codec_name"] == "aac" and tracks[0].get("profile") == "LC":
            args.extend(["-c:a", "copy"])
        else:
            args.extend(["-af", f"atrim=end={total/scale:.9f}", "-c:a", "aac", "-b:a", "192k"])
    ffmpeg(*args, dest)
    actual = timeline(dest)
    if (len(actual["ticks"]) != len(ticks) or
            max(abs(a-b) for a,b in zip(actual["times"], meta["times"])) > .0001 or
            abs(sum(actual["ticks"])/actual["scale"] - total/scale) > .001):
        raise ValueError("Export timing differs from the original. Inspect timing.ffconcat.")
    ffmpeg("-i", video, "-i", dest, "-filter_complex",
           "[0:v]pad=ceil(iw/2)*2:ceil(ih/2)*2,setsar=1,setpts=PTS-STARTPTS[a];"
           "[1:v]setpts=PTS-STARTPTS[b];[a][b]hstack=inputs=2:shortest=1,"
           "scale='min(1440,iw)':-2[v]", "-map", "[v]", "-an", "-c:v", "libx264",
           "-crf", 20, "-pix_fmt", "yuv420p", "-fps_mode", "vfr", root / "compare.mp4")
    print(f"Verified {len(ticks)} frames: {dest}")
