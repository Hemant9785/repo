import inspect
from transformers.models.idefics3.processing_idefics3 import Idefics3Processor

print(inspect.getsource(Idefics3Processor.__call__))
