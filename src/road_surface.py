"""Conservative semantic corroboration of dark pavement missed by TwinLiteNet.

Neither a second network's road label nor a colour match alone opens a path.
Only their intersection connected to current primary-road seeds can add pixels.
The main planner still checks continuity, objects and camera orientation.
"""
import cv2
import numpy as np

SOURCE = "https://huggingface.co/Xenova/segformer-b0-finetuned-cityscapes-512-1024/resolve/498e4add74041c22a9908388f600d836d57f06ea/onnx/model.onnx"
SHA256 = "ffd5ceb33f7c7a969bc69d3ad7ab06017de15c42085e7ed10be8ed8d23b10fec"


def surface_tensor(frame):
    # Export's documented RGB rescale and ImageNet normalization; dimensions
    # are dynamic. Keep the 16:9 view instead of distorting the road to a square.
    image = cv2.resize(frame, (512,288)).astype(np.float32)[:, :, ::-1]/255
    image = (image-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    return np.ascontiguousarray(image.transpose(2,0,1)[None])


def surface_mask(logits):
    if logits.ndim != 4 or logits.shape[:2] != (1,19):
        raise ValueError(f"Unexpected Cityscapes logits {logits.shape}")
    scores = logits[0]-logits[0].max(axis=0)
    exp = np.exp(scores)
    probability = exp[0]/exp.sum(axis=0)
    return (probability >= .60).astype(np.uint8)


def marking_limits(eligible, lines, roof):
    """Existing lane boundaries veto additions outside their local envelope."""
    if lines is None:
        return eligible
    small = cv2.resize(lines,(480,270),interpolation=cv2.INTER_NEAREST)
    yy,xx = np.indices(small.shape)
    for sign in (-1,1):
        samples = []
        for y in range(65,max(66,round((roof-.01)*270))):
            xs = np.flatnonzero(small[y])
            xs = xs[(xs-240)*sign >= 15]
            if len(xs):
                samples.append((y,int(xs[-1] if sign < 0 else xs[0])))
        if len(samples) < 6:
            continue
        points = np.asarray(samples)
        slope,intercept = np.polyfit(points[:,0],points[:,1],1)
        residual = np.abs(points[:,1]-(slope*points[:,0]+intercept))
        good = residual <= 4
        if good.sum() < 6 or good.mean() < .7:
            continue
        slope,intercept = np.polyfit(points[good,0],points[good,1],1)
        boundary = slope*yy+intercept
        # Do not extrapolate beyond the actual supported vertical interval.
        band = (yy >= points[good,0].min()) & (yy <= points[good,0].max())
        eligible &= ~band | ((xx-boundary)*sign <= 0)
    return eligible


def refine_road(frame, primary, semantic, ego_mask, lines=None):
    image = cv2.resize(frame,(480,270),interpolation=cv2.INTER_AREA)
    raw = cv2.resize(primary,(480,270),interpolation=cv2.INTER_NEAREST)
    semantic = cv2.resize(semantic,(480,270),interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    green = (hsv[:,:,0] >= 25) & (hsv[:,:,0] <= 95) & (hsv[:,:,1] >= 35)
    neutral = (hsv[:,:,1] < 110) & (hsv[:,:,2] > 20) & (hsv[:,:,2] < 160) & ~green
    domain = np.zeros(raw.shape,bool)
    domain[65:259,77:398] = True
    left,top,right,bottom = ego_mask
    domain[round(top*270):round(bottom*270),round(left*480):round(right*480)] = False
    seeds = (raw > 0) & neutral & domain
    if seeds.sum() < .008*raw.size:
        return primary, 0.
    colour = np.median(lab[seeds],axis=0)
    compatible = (np.abs(lab.astype(np.float32)-colour) < (35,6,6)).all(axis=2)
    eligible = (semantic > 0) & compatible & neutral & domain
    eligible = marking_limits(eligible,lines,top)
    count,labels,_,_ = cv2.connectedComponentsWithStats(eligible.astype(np.uint8))
    if count <= 1:
        return primary, 0.
    votes = np.bincount(labels[seeds],minlength=count)
    votes[0] = 0
    chosen = int(votes.argmax())
    if votes[chosen] < .006*raw.size:
        return primary, 0.
    supported = labels == chosen
    added = float((supported & (raw == 0)).mean())
    if not added:
        return primary, 0.
    extra = cv2.resize(supported.astype(np.uint8),primary.shape[::-1],interpolation=cv2.INTER_NEAREST)
    return np.maximum(primary,extra), added
