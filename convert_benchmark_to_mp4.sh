ffmpeg -y \
  -i benchout/hevc_crf28.mkv \
  -c:v libx264 \
  -preset medium \
  -crf 18 \
  -pix_fmt yuv420p \
  benchout/hevc_crf28.mp4
