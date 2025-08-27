from enum import Enum
from typing import Dict, Type

# Import model classes from their respective modules
from .fcvae import FCVAE
from .tcvae import TCVAE

# List containing all model classes to be used.
__models = [FCVAE, TCVAE]


# StrEnum allows for the creation of Enum classes where members are also instances of str.
class StrEnum(str, Enum):
    pass


# Creating an Enum type for model names, where each Enum member's name and value are the model class name.
Model = StrEnum("Model", {model.__name__: model.__name__ for model in __models})

# Dictionary mapping Enum model names to their respective classes for quick lookup.
MODELS_DICT: Dict[Model, Type] = {Model(model.__name__): model for model in __models}  # type: ignore


def __get_model(model: Model) -> Type:  # type: ignore
    """
    Private helper function to retrieve the model class from the MODELS_DICT based on the Model enum.
    """
    return MODELS_DICT[model]


def create_model(model_config: dict, dataset_params: dict):
    """
    Creates an instance of a model based on the configuration and dataset parameters.
    """
    model_type = model_config["type"]
    model_class = __get_model(model_type)
    return model_class(dataset_params, model_config)


def load_model(model_config: dict, dataset_params: dict, checkpoint_path: str):
    """
    Loads a model from a checkpoint.
    """
    model_type = model_config["type"]
    model_class = __get_model(model_type)
    return model_class.load_from_checkpoint(
        checkpoint_path, dataset_params=dataset_params
    )
