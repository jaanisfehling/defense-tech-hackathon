ffmpeg -y \
  -i stabilized_benchout/stabilized/reconstructed_ffv1.mkv \
  -c:v libx264 \
  -preset medium \
  -crf 18 \
  -pix_fmt yuv420p \
  stabilized_benchout/stabilized/reconstructed_ffv1.mp4
