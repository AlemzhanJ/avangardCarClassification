#!/usr/bin/env bash
# Cut the stills and the camera move into a vertical reel: make_reel.sh [out dir]
# Expects step1..5.png, step5_dark.png and move/%04d.png in that folder.
set -euo pipefail
cd "${1:-out}"
FPS=30
S=1080:1920
zoom() { # still, frames, output: slow zoom, supersampled so it does not jitter
  ffmpeg -v error -y -i "$1" -vf "scale=2160:3840,zoompan=z='1+0.035*on/$2':x='iw/2-iw/zoom/2':y='ih*0.6-ih*0.6/zoom':d=$2:s=1080x1920:fps=$FPS,format=yuv420p" \
    -c:v libx264 -crf 14 -preset fast "$3"
}
mkdir -p cut
for n in 1 2 3 4; do zoom step$n.png 42 cut/$n.mp4; done
# Step 5: half a second of dark, two flickers, then the lamp stays on.
ON="gt(between(N,15,16)+between(N,21,23)+gte(N,29),0)"
ffmpeg -v error -y -loop 1 -framerate $FPS -t 2.4 -i step5_dark.png -loop 1 -framerate $FPS -t 2.4 -i step5.png \
  -filter_complex "[0]format=gbrp[a];[1]format=gbrp[b];[a][b]blend=all_expr='if($ON,B,A)',format=yuv420p" -c:v libx264 -crf 14 -preset fast cut/5.mp4
# Step 6: the rendered push at 24 fps, held for a second at the end.
ffmpeg -v error -y -framerate 24 -i move/%04d.png -vf "scale=$S:flags=lanczos,tpad=stop_mode=clone:stop_duration=1,fps=$FPS,format=yuv420p" \
  -c:v libx264 -crf 14 -preset fast cut/6.mp4
printf "file '%s.mp4'\n" 1 2 3 4 5 6 > cut/list.txt
ffmpeg -v error -y -f concat -i cut/list.txt -c:v libx264 -crf 19 -preset slow -pix_fmt yuv420p -movflags +faststart reel.mp4
ffprobe -v error -show_entries stream=width,height,r_frame_rate,nb_frames,duration -of default=nw=1 reel.mp4
