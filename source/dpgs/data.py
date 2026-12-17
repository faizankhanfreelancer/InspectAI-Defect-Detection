"""Native steel masks, grouped splitting, audited cohorts and paired crops."""
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path, PurePosixPath
import hashlib
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .core import CLASSES, MEAN, STD, TILE, OVERLAP, atomic, freeze, read, sha

NATIVE = (256, 1600)
PARTS = ("train", "val", "test")


def decode_rle(encoded, shape=NATIVE):
    values = str(encoded).split()
    if len(values) % 2:
        raise ValueError("An RLE must have start-length pairs")
    flat = np.zeros(int(np.prod(shape)), np.uint8)
    previous = 0
    for start, count in np.asarray(values, dtype=np.int64).reshape(-1, 2):
        start = int(start) - 1
        end = start + int(count)
        if start < previous or count <= 0 or end > flat.size:
            raise ValueError("Invalid or overlapping RLE run")
        flat[start:end] = 1
        previous = end
    return flat.reshape(shape, order="F")


def extract_dataset(archive, dest, expected=12568):
    if dest.is_dir():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        names = [PurePosixPath(n) for n in z.namelist()]
        entries = [p for p in names if p.name == "train.csv"]
        if len(entries) != 1:
            raise ValueError("Expected one official train.csv")
        csv_path = entries[0]
        images = [p for p in names if p.parent == csv_path.parent / "train_images" and p.suffix.lower() == ".jpg"]
        if len(images) != expected or len({p.name for p in images}) != expected:
            raise ValueError(f"Expected {expected} distinct labeled-pool images, found {len(images)}")
        stage = Path(tmp) / "raw"
        (stage / "train_images").mkdir(parents=True)
        from shutil import copyfileobj
        for member, target in [(csv_path, stage / "train.csv"), *((p, stage / "train_images" / p.name) for p in images)]:
            with z.open(member.as_posix()) as src, target.open("wb") as dst:
                copyfileobj(src, dst)
        stage.rename(dest)


def rgb(path):
    value = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if value is None:
        raise ValueError(f"Cannot decode image {path}")
    return cv2.cvtColor(value, cv2.COLOR_BGR2RGB)


def profile(mask, image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    residual = np.abs(gray - cv2.blur(gray, (3, 3)))
    output = []
    for channel in mask:
        n, ids, stats, _ = cv2.connectedComponentsWithStats(channel, connectivity=8)
        w, h, area = stats[1:, 2:].T
        detail = np.bincount(ids.ravel(), weights=residual.ravel(), minlength=n)[1:] / area
        output.append([int((area <= 64).sum()), int(((area > 64) & (area <= 256)).sum()),
                       int((area > 256).sum()), int(((area <= 64) & (detail < .04)).sum()),
                       int(((np.minimum(w, h) <= 3) & (np.maximum(w, h) >= 3 * np.minimum(w, h))).sum())])
    return output


def group_rows(rows, radius=3):
    """Exact source IDs plus a transitive Hamming-distance graph on 64-bit dHash."""
    if not 0 <= radius <= 7:
        raise ValueError("Hamming radius must be in [0,7]")
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    buckets, sources = defaultdict(dict), {}
    for i, row in enumerate(rows):
        for source in row.get("sources", []):
            merge(i, sources.setdefault(source, i))
        value = row["dhash"]
        for band, (start, end) in enumerate(zip(np.linspace(0, 64, radius + 2, dtype=int)[:-1],
                                                np.linspace(0, 64, radius + 2, dtype=int)[1:])):
            bucket = buckets[band, (value >> int(start)) & ((1 << int(end - start)) - 1)]
            for other, j in bucket.items():
                if (value ^ other).bit_count() <= radius:
                    merge(i, j)
            bucket.setdefault(value, i)
    for i, row in enumerate(rows):
        row["group"] = rows[root(i)]["id"]


def allocate(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    if len(groups) < 3:
        raise ValueError("Need at least three independent groups")
    features = []
    for name, members in groups.items():
        y = np.array([row["labels"] for row in members], dtype=bool)
        features.append((name, np.r_[len(members), (~y.any(1)).sum(), y.sum(0)]))
    totals = np.stack([v for _, v in features]).sum(0)
    weight = 1 / np.maximum(totals, 1)
    targets = np.array([.70,.15,.15])[:, None] * totals
    np.random.default_rng(seed).shuffle(features)
    features.sort(key=lambda item: float(item[1] @ weight), reverse=True)
    used, has, assigned = np.zeros_like(targets), np.zeros(3, int), {}
    for i, (group, vector) in enumerate(features):
        cost = (((used + vector - targets) * weight) ** 2 - ((used - targets) * weight) ** 2).sum(axis=1)
        allowed = np.flatnonzero(has == 0) if len(features) - i == (has == 0).sum() else np.arange(3)
        split = allowed[np.argmin(cost[allowed])]
        used[split] += vector
        has[split] += 1
        assigned[group] = PARTS[split]
    return [dict(row, split=assigned[row["group"]]) for row in rows]


def support(rows):
    y = np.array([r["labels"] for r in rows], dtype=bool).reshape(-1, 4)
    profiles = np.array([r["profile"] for r in rows], dtype=int).reshape(-1, 4, 5)
    return dict(images=len(rows), groups=len({r["group"] for r in rows}), normal=int((~y.any(1)).sum()),
                positive_images=y.sum(0).tolist(), micro_images=(profiles[:, :, 0] > 0).sum(0).tolist(),
                micro_groups=[len({r["group"] for r in rows if r["profile"][i][0]}) for i in range(4)],
                components=profiles.sum(0).tolist())


def audit(raw, out, seed, source_map=None, shape=NATIVE, minimum=8):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    files = sorted((raw / "train_images").glob("*.jpg"))
    frame = pd.read_csv(raw / "train.csv", keep_default_na=False, dtype=str)
    if "ImageId_ClassId" in frame:
        frame[["ImageId", "ClassId"]] = frame.ImageId_ClassId.str.rsplit("_", n=1, expand=True)
    names = {p.name for p in files}
    labels = defaultdict(dict)
    for image, cls, rle in frame[["ImageId", "ClassId", "EncodedPixels"]].itertuples(index=False, name=None):
        if image not in names or cls not in {"1","2","3","4"} or int(cls) in labels[image]:
            raise ValueError(f"Invalid or duplicate annotation {image} / {cls}")
        labels[image][int(cls)] = rle
    sources = {}
    if source_map:
        mapping = pd.read_csv(source_map, dtype=str, keep_default_na=False)
        if mapping.image_id.duplicated().any() or set(mapping.image_id) - names:
            raise ValueError("Invalid source map")
        sources = dict(zip(mapping.image_id, mapping.source))
    rows, seen, excluded = [], {}, []
    samples = set()
    for file in files:
        image = rgb(file)
        if image.shape[:2] != shape:
            raise ValueError(f"Unexpected dimensions for {file.name}: {image.shape}")
        mask = np.stack([decode_rle(labels[file.name].get(cls, ""), shape) for cls in CLASSES])
        identity = hashlib.sha256(image.tobytes()).hexdigest()
        mask_id = hashlib.sha256(mask.tobytes()).hexdigest()
        source = sources.get(file.name, "")
        if identity in seen:
            old, signature = seen[identity]
            if mask_id != signature:
                raise ValueError(f"Exact duplicate with conflicting annotations: {file.name}")
            if source:
                old["sources"].append(source)
            excluded.append(file.name)
            continue
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (9,8), interpolation=cv2.INTER_AREA)
        d_hash = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")
        active = mask.any(axis=(1,2)).tolist()
        entry = dict(id=file.name, labels=active, profile=profile(mask,image), shape=list(shape),
                     image_sha256=sha(file), mask_sha256=mask_id, dhash=d_hash, sources=[source] if source else [])
        rows.append(entry)
        seen[identity] = entry, mask_id
        for i, present in enumerate(active):
            if present and i not in samples:
                preview = image.copy()
                preview[mask[i].astype(bool)] = [255,46,73]
                sample = cv2.cvtColor(np.concatenate((image,preview)), cv2.COLOR_RGB2BGR)
                preview_path = out / "audit_previews"
                preview_path.mkdir(exist_ok=True)
                cv2.imwrite(str(preview_path / f"class_{i+1}.png"),sample)
                samples.add(i)
        if len(rows) % 1000 == 0:
            print(f"Audited {len(rows)} unique images", flush=True)
    group_rows(rows)
    for offset in range(12):
        allocated = allocate(rows, seed + offset)
        stats = {split: support([r for r in allocated if r["split"] == split]) for split in PARTS}
        if all(min(s["positive_images"]) >= minimum and min(s["micro_images"]) >= minimum
               and min(s["micro_groups"]) >= min(4,minimum) and s["normal"] >= minimum for s in stats.values()):
            break
    else:
        raise ValueError(f"Group-separated support is insufficient for per-class analysis: {stats}")
    counts = Counter(r["group"] for r in allocated)
    result = dict(rows=allocated, annotation_sha256=sha(raw/"train.csv"), excluded=excluded,
                  allocation_seed=seed+offset, split_ratios={k:v["images"]/len(rows) for k,v in stats.items()},
                  largest_groups=counts.most_common(12), patch_grid_counts={k:sum(len(points(*r["shape"])) for r in allocated if r["split"]==k) for k in PARTS},
                  support=stats, size_columns=["small","medium","large","faint_small","thin"])
    # JSON serialization makes the stored representation stable across invocations.
    import json
    freeze(path,json.loads(json.dumps(result)))
    return path


def choose_pilot(rows, seed, cap=640):
    train = [r for r in rows if r["split"] == "train"]
    groups = defaultdict(list)
    for row in train:
        groups[row["group"]].append(row)
    values = {}
    quota = np.array([40]*4+[15]*4+[90]+[6]*4)
    for key, items in groups.items():
        s = support(items)
        values[key] = (len(items), np.r_[s["positive_images"], s["micro_images"], s["normal"], s["micro_groups"]])
    order = sorted(groups)
    np.random.default_rng(seed).shuffle(order)
    chosen, seen, count = set(), np.zeros_like(quota), 0
    while np.any(seen < quota):
        deficit = np.maximum(quota-seen,0)
        can = [k for k in order if k not in chosen and count+values[k][0]<=cap]
        best = max(can, key=lambda k: (np.minimum(deficit,values[k][1])/quota).sum()/values[k][0], default=None)
        if best is None or not np.any(values[best][1] * deficit):
            raise ValueError(f"Training quotas infeasible under cap {cap}. Remaining {deficit.tolist()}.")
        chosen.add(best)
        count += values[best][0]
        seen += values[best][1]
    for key in order:
        if key not in chosen and count+values[key][0]<=cap:
            chosen.add(key)
            count += values[key][0]
    training = [r for r in train if r["group"] in chosen]
    val = sorted((r for r in rows if r["split"]=="val"), key=lambda r: hashlib.sha256(
        f"{seed}:{r['id']}".encode()).hexdigest())
    for length in sorted({min(n,len(val)) for n in (256,384,512,768,len(val))}):
        selection = val[:length]
        s = support(selection)
        if min(s["positive_images"])>=15 and min(s["micro_images"])>=6 and min(s["micro_groups"])>=4:
            return training, selection
    raise ValueError("Representative validation prefixes do not support all four classes and micro-defect strata")


def points(height, width, tile=TILE, overlap=OVERLAP):
    def starts(n,t):
        end=max(0,n-t)
        return sorted({*range(0,end+1,t-overlap),end})
    return [(y,x) for y in starts(height,tile[0]) for x in starts(width,tile[1])]


def crop(array, point, tile=TILE, mode="edge"):
    y,x=point
    h,w=tile
    result=array[y:y+h,x:x+w]
    return np.pad(result,[(0,h-result.shape[0]),(0,w-result.shape[1])]+[(0,0)]*(array.ndim-2),mode=mode)


def tensor(image):
    x=torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1))).float()/255
    return (x-x.new_tensor(MEAN)[:,None,None])/x.new_tensor(STD)[:,None,None]


def relight(image, condition, rng):
    image = image.astype(np.float32)/255
    h,w = image.shape[:2]
    y,x=np.mgrid[0:1:complex(h),0:1:complex(w)].astype(np.float32)
    cx,cy=rng.uniform(.3,.7,2)
    radius=.13 if condition.startswith("highlight") else .21
    field=np.exp(-(((x-cx)/radius)**2+((y-cy)/.29)**2)/2)[...,None]
    if condition in ("glare","glare_mild","highlight","highlight_strong","shadow"):
        changed=image+{"glare":.64,"glare_mild":.31,"highlight":.22,"highlight_strong":.36,"shadow":-.42}[condition]*field
    elif condition=="low":
        changed=image*.58
    elif condition=="high":
        changed=image*1.33
    elif condition=="gradient":
        changed=image*(.66+.62*x[...,None])
    elif condition=="contrast":
        changed=.5+(image-.5)*.72
    elif condition=="gamma":
        changed=image**1.45
    else:
        changed=image
    eligible=(changed.max(2)<.99)&(changed.mean(2)>.035)
    result=np.uint8(np.round(changed.clip(0,1)*255))
    lift=((result.astype(np.float32)/255-image) @ np.array([.299,.587,.114],np.float32)) >= .035
    return result,eligible,lift


def load_item(raw, labels, row, verify=False):
    path=raw/"train_images"/row["id"]
    image=rgb(path)
    mask=np.stack([decode_rle(labels[row["id"]].get(c,""),tuple(row["shape"])) for c in CLASSES])
    if image.shape[:2]!=tuple(row["shape"]):
        raise ValueError("Prepared image shape changed")
    if verify and (sha(path)!=row["image_sha256"] or hashlib.sha256(mask.tobytes()).hexdigest()!=row["mask_sha256"]):
        raise ValueError(f"Prepared image or mask identity changed for {row['id']}")
    return image,mask


def read_labels(raw):
    frame=pd.read_csv(raw/"train.csv",keep_default_na=False,dtype=str)
    if "ImageId_ClassId" in frame:
        frame[["ImageId", "ClassId"]] = frame.ImageId_ClassId.str.rsplit("_", n=1, expand=True)
    result=defaultdict(dict)
    for image,cls,rle in frame[["ImageId","ClassId","EncodedPixels"]].itertuples(index=False,name=None):
        result[image][int(cls)]=rle
    return result


class Crops(Dataset):
    def __init__(self, raw, labels, rows, balanced, budget, seed, tile=TILE, overlap=OVERLAP):
        self.raw,self.labels,self.rows,self.budget,self.seed,self.tile=raw,labels,rows,budget,seed,tile
        pools=defaultdict(list)
        for i,row in enumerate(rows):
            _,mask=load_item(raw,labels,row,verify=True)
            for point in points(*row["shape"],tile,overlap):
                pools["grid"].append((i,point))
                if balanced:
                    content=crop(mask.transpose(1,2,0),point,tile,"constant").any((0,1))
                    for label in np.flatnonzero(content):
                        pools[f"positive{label}"].append((i,point))
                    if not content.any():
                        pools["hard" if any(row["labels"]) else "normal"].append((i,point))
            if balanced:
                for label,channel in enumerate(mask):
                    _,_,stats,centers=cv2.connectedComponentsWithStats(channel,connectivity=8)
                    for (x,y),area in zip(centers[1:],stats[1:,cv2.CC_STAT_AREA]):
                        if area<=64:
                            p=(int(np.clip(round(y)-tile[0]//2,0,max(0,mask.shape[1]-tile[0]))),
                               int(np.clip(round(x)-tile[1]//2,0,max(0,mask.shape[2]-tile[1]))))
                            pools[f"micro{label}"].append((i,p))
        self.pools=pools
        self.balanced=balanced
        self.set_epoch(0)

    def set_epoch(self,epoch):
        self.epoch=epoch
        rng=np.random.default_rng([self.seed,epoch])
        draws = {"grid": self.budget}
        if self.balanced:
            draws = {f"positive{i}":self.budget//10 for i in range(4)}
            draws.update({f"micro{i}":self.budget//16 for i in range(4)})
            draws["normal"]=self.budget//4
            draws["hard"]=self.budget-sum(draws.values())
        self.plan=[]
        for label,n in draws.items():
            pool=self.pools[label]
            if not pool and label=="hard":
                pool=self.pools["normal"]
            if n and not pool:
                raise ValueError(f"Missing training crop pool {label}")
            self.plan.extend(pool[i] for i in rng.choice(len(pool),n,replace=n>len(pool)))
        rng.shuffle(self.plan)
        return draws

    def __len__(self):
        return len(self.plan)

    @lru_cache(maxsize=8)
    def sample(self, i):
        return load_item(self.raw,self.labels,self.rows[i])

    def __getitem__(self,index):
        i,p=self.plan[index]
        image,mask=self.sample(i)
        v=crop(np.ones(image.shape[:2],np.uint8),p,self.tile,"constant").astype(bool)
        image=crop(image,p,self.tile)
        mask=crop(mask.transpose(1,2,0),p,self.tile,"constant")
        rng=np.random.default_rng([self.seed,self.epoch,index])
        if rng.random()<.5:
            image,mask,v=image[:,::-1],mask[:,::-1],v[:,::-1]
        condition=rng.choice(("highlight","highlight_strong")) if rng.random()<.5 else rng.choice(
            ("clean","low","high","shadow","gradient","gamma","contrast"))
        changed,valid,lift=relight(image,condition,rng)
        if not condition.startswith("highlight"):
            lift[:]=False
        return (tensor(image),tensor(changed),torch.from_numpy(mask.transpose(2,0,1).copy()).float(),
                torch.from_numpy(v[None].copy()), torch.from_numpy((v&valid)[None].copy()),
                torch.from_numpy(lift[None].copy()))
