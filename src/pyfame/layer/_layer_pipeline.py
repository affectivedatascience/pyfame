from ._layer import Layer
from cv2.typing import MatLike
from pyfame.layer.manipulations.colour._layer_colour_recolour import LayerColourRecolour
from pyfame.layer.manipulations.overlay._layer_overlay import LayerOverlay

class LayerPipeline:
    """
    A container class that sequentially applies layers to a given input image/frame. 

    Notes
    -----
    - `apply_layers()` provides distinct behavour for 
    `LayerColourRecolour` and `LayerOverlay` as they require 
    blendshapes from the mediapipe FaceLandmarker task.
    """
    
    def __init__(self):
        self.layers = []

    def add_layer(self, layer:Layer):
        self.layers.append(layer)
    
    def add_layers(self, layers:list[Layer]):
        if not self.layers:
            self.layers = layers
        else:
            self.layers.extend(layers)

    # DEPRICATED in the future
    def enforce_layer_ordering(self) -> list[Layer]:
        """ Reorder layer list such that non-weighted manipulations (i.e. masking, occlusion, overlay)
        are processed last, to not disrupt the weighted manipulations manipulations
        """
        weighted = []
        non_weighted = []

        for layer in self.layers:
            if layer.supports_weight():
                weighted.append(layer)
            else:
                non_weighted.append(layer) 
        
        weighted.extend(non_weighted)
        return weighted
    
    def apply_layers(self, landmarker_coordinates:list[tuple[int,int]], frame:MatLike, dt:float, **kwargs) -> MatLike:
        self.layers = self.enforce_layer_ordering()
        blendshapes = kwargs.get("blendshapes", None)
        frame_modified = frame

        for layer in enumerate(self.layers):
            if isinstance(layer, (LayerColourRecolour, LayerOverlay)):
                frame_modified = layer.apply_layer(
                    landmarker_coordinates = landmarker_coordinates,
                    frame = frame_modified, 
                    dt = dt, 
                    blendshapes = blendshapes
                )
            else:
                frame_modified = layer.apply_layer(
                    landmarker_coordinates = landmarker_coordinates,
                    frame = frame_modified,
                    dt = dt
                )

        return frame_modified

__all__ = ["LayerPipeline"]