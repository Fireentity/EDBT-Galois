import json
from typing import Type, Dict, Any

class RuntimeTypeAdapterFactory:
    """
    A generic factory for runtime polymorphic deserialization in Python.

    This class allows you to deserialize JSON objects (or Python dictionaries)
    into instances of different classes based on a discriminator field (e.g., "type").
    It is a Python equivalent of Gson's RuntimeTypeAdapterFactory, but fully generic.

    Usage:
        1. Create an instance of RuntimeTypeAdapterFactory, optionally specifying
           the discriminator field (default is "type").
        2. Register your classes with a unique key corresponding to their type.
        3. Use `from_dict` or `from_json` to deserialize a dictionary or JSON string
           into an instance of the correct class.

    Example:
        factory = RuntimeTypeAdapterFactory()
        factory.register_type("dog", Dog)
        factory.register_type("cat", Cat)

        json_data = '{"type": "dog", "name": "Fido"}'
        obj = factory.from_json(json_data)
        print(obj.speak())  # Output: "Fido says Woof"
    """

    def __init__(self, type_field: str = "type"):
        """
        Initialize the factory.

        Args:
            type_field (str): The JSON/dict field used to determine the concrete class.
        """
        self.type_field = type_field
        self.type_map: Dict[str, Type] = {}

    def register_type(self, key: str, cls: Type):
        """
        Register a concrete class with a unique key.

        Args:
            key (str): The discriminator value that identifies the class in JSON/dict.
            cls (Type): The class to instantiate when the key is encountered.
        """
        self.type_map[key] = cls

    def from_dict(self, data: Dict[str, Any]):
        """
        Deserialize a dictionary into an instance of the appropriate class.

        Args:
            data (Dict[str, Any]): The dictionary to deserialize. Must include the type_field.

        Returns:
            An instance of the registered class corresponding to the discriminator key.

        Raises:
            ValueError: If the type key in the data is not registered.
        """
        type_key = data.get(self.type_field)
        if type_key not in self.type_map:
            raise ValueError(f"Unknown type: {type_key}")
        cls = self.type_map[type_key]
        kwargs = {k: v for k, v in data.items() if k != self.type_field}
        return cls(**kwargs)

    def from_json(self, json_str: str):
        """
        Deserialize a JSON string into an instance of the appropriate class.

        Args:
            json_str (str): JSON string representing the object.

        Returns:
            An instance of the registered class corresponding to the discriminator key.
        """
        data = json.loads(json_str)
        return self.from_dict(data)
