"""Use a previous workspace view in the otherwise masked third image slot."""
import numpy as np
from collections import deque

SLOT="right_wrist_0_rgb"
def inject(sample, previous):
    if previous is None:
        return sample
    if sample["image_mask"][SLOT]:
        raise ValueError("third camera already in use")
    if previous.shape != sample["image"]["base_0_rgb"].shape:
        raise ValueError("camera dimensions changed")
    return {**sample,"image":{**sample["image"],SLOT:previous.copy()},
            "image_mask":{**sample["image_mask"],SLOT:np.True_}}

class History:
    def __init__(self, lag=15):
        if lag<1:
            raise ValueError("lag must be positive")
        self.frames=deque(maxlen=lag)
        self.last=None

    def push(self, episode, frame, sample):
        if self.last != (episode,frame-1):
            self.frames.clear()
        past=self.frames[0] if len(self.frames)==self.frames.maxlen else None
        result=inject(sample,past)
        self.frames.append(sample["image"]["base_0_rgb"].copy())
        self.last=(episode,frame)
        return result
