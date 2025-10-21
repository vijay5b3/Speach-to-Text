import sounddevice as sd
from pprint import pprint
print('Host APIs:')
for i,h in enumerate(sd.query_hostapis()):
    print(i, h['name'])
print('\nDevices:')
for i,d in enumerate(sd.query_devices()):
    print(i, d['name'], 'in', d.get('max_input_channels'), 'out', d.get('max_output_channels'), 'default_sr', d.get('default_samplerate'))

idx=13
try:
    print('\nDevice 13 info:')
    pprint(sd.query_devices(idx))
    print('\nCheck input settings for device 13 at 16000 Hz, 2 channels:')
    try:
        sd.check_input_settings(device=idx, samplerate=16000, channels=2)
        print('check_input_settings passed for 16000Hz/2ch')
    except Exception as e:
        print('check_input_settings failed:', e)
    print('\nCheck input settings for device 13 at default samplerate:')
    try:
        sr = int(sd.query_devices(idx)['default_samplerate'])
        sd.check_input_settings(device=idx, samplerate=sr, channels=2)
        print('check_input_settings passed for default_sr', sr)
    except Exception as e:
        print('check_input_settings failed for default sr:', e)
except Exception as e:
    print('Error querying device 13:', e)
