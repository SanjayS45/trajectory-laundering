import json,wave
from pathlib import Path
import av
import numpy as np
from PIL import Image
base=Path(__file__).resolve().parents[2]
src=base/'work/umi-clip'
video=base/'outputs/HexFellow wrist replay/Bottle replay.mp4'
preview=Image.new('RGB',(900,326))
with av.open(str(video)) as container:
    v=container.streams.video[0]
    v.codec_context.thread_count=2
    stamps=[]
    for i,frame in enumerate(container.decode(video=0)):
        stamps.append(float(frame.pts*frame.time_base))
        if i in [0,136,412,700,852,866]:
            slot=[0,136,412,700,852,866].index(i)
            preview.paste(frame.to_image().resize((300,163)),(slot%3*300,slot//3*163))
assert len(stamps)==867 and np.allclose(np.diff(stamps),.05)
preview.save(base/'work/bottle-replay/wrist-review.jpg')
with av.open(str(video)) as container:
    signal=np.concatenate([f.to_ndarray().flatten() for f in container.decode(audio=0)])
origin=json.loads((base/'outputs/Bottle motion audit/audit.json').read_text())['time_origin_ns']
for t,folder in [(6,'20261121T224016Z'),(24,'20261121T224016Z'),(40,'20261121T224046Z')]:
    meta=json.loads((src/folder/'meta.json').read_text())
    with wave.open(str(src/folder/'audio.wav')) as f:
        f.setpos(round(((origin-meta['audio_start'])/1e9+t)*48000))
        old=np.frombuffer(f.readframes(10000),dtype='<i2')
    correlation=np.corrcoef(old,signal[t*48000:t*48000+len(old)])[0,1]
    assert correlation>.95
    print(t,correlation)
print('Verified 867 video frames and source-aligned audio from both MCAP chunks.')
