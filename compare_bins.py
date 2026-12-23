import math, struct, sys

def load(path):
    with open(path, 'rb') as f:
        data = f.read()
    return list(struct.unpack('<%dd' % (len(data) // 8), data))

def compare(ref_path, test_path):
    a = load(ref_path)
    b = load(test_path)
    assert len(a) == len(b)
    na = nb = 0.0
    md = 0.0
    for i in range(0, len(a), 4):
        ra, rb = a[i:i+4], b[i:i+4]
        md = max(md, abs(ra[0] - rb[0]))
        for k in range(1, 4):
            na += (ra[k] - rb[k]) ** 2
            nb += ra[k] ** 2
    print(test_path, "relative_velocity=", math.sqrt(na / nb), "max_density=", md)

compare('hentc1.bin', 'hentc15.bin')
compare('hentc1.bin', 'hentc16.bin')
compare('hentc1.bin', 'hentc18.bin')
compare('hentc1.bin', 'hentc19.bin')
compare('hentc1.bin', 'tcec17.bin')
compare('hentc1.bin', 'tcec18.bin')
compare('hentc1.bin', 'tcec19.bin')
