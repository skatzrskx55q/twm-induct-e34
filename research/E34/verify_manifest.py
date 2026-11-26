"""Check all packaged file hashes and Word copy. Run BEFORE recomputations."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
manifest=json.loads((root/'E34_MANIFEST_SHA256.json').read_text())
for p,digest in manifest.items():
 target=root/p;assert target.is_file(),p
 got=hashlib.sha256(target.read_bytes()).hexdigest();assert got==digest,(p,got,digest)
print('PASS',len(manifest),'files verified; no data missing')
