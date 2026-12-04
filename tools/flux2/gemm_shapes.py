"""Source-derived FLUX.2-dev BF16 DiT GEMMs for batch-1 1280x720 TP1/SP1."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GEMMShape:
    name: str
    m: int
    n: int
    k: int
    calls_per_forward: int
    scope: str
    bias: bool = False
    @property
    def useful_flops(self):
        return 2*self.m*self.n*self.k
    @property
    def minimum_io_bytes(self):
        return 2*(self.m*self.k+self.n*self.k+self.m*self.n)
    @property
    def flydsl_selected(self):
        return self.m >= 256 and self.k >= 256
    def record(self):
        return dict(asdict(self), useful_flops=self.useful_flops,
                    minimum_io_bytes=self.minimum_io_bytes,
                    minimum_io_arithmetic_intensity=self.useful_flops/self.minimum_io_bytes,
                    flydsl_selected=self.flydsl_selected,
                    a_strides=[self.k,1], b_strides=[1,self.k], c_strides=[self.n,1])


SHAPES = (
    GEMMShape('single_input',4112,55296,6144,48,'trunk'),
    GEMMShape('single_output',4112,6144,24576,48,'trunk'),
    GEMMShape('image_ff_input',3600,36864,6144,8,'trunk'),
    GEMMShape('image_ff_output',3600,6144,18432,8,'trunk'),
    GEMMShape('image_qkvo',3600,6144,6144,32,'trunk'),
    GEMMShape('text_ff_input',512,36864,6144,8,'trunk'),
    GEMMShape('text_ff_output',512,6144,18432,8,'trunk'),
    GEMMShape('text_qkvo',512,6144,6144,32,'trunk'),
    GEMMShape('context_embed',512,6144,15360,1,'boundary'),
    GEMMShape('image_embed',3600,6144,128,1,'boundary'),
    GEMMShape('final_projection',3600,128,6144,1,'boundary'),
    GEMMShape('time_guidance_input',1,6144,256,2,'conditioning'),
    GEMMShape('time_guidance_output',1,6144,6144,2,'conditioning'),
    GEMMShape('double_modulation',1,36864,6144,2,'conditioning'),
    GEMMShape('single_modulation',1,18432,6144,1,'conditioning'),
    GEMMShape('final_modulation',1,12288,6144,1,'conditioning'),
)


def selected_shapes(scope='trunk'):
    return [shape for shape in SHAPES if scope == 'all' or shape.scope == scope]


if __name__ == '__main__':
    import json
    print(json.dumps([shape.record() for shape in SHAPES],indent=2))
