from typing import Union

from pydantic import BaseModel
from pydantic import Field

from .query_executor.dice_json_mode_query_executor_config import DICEJsonModeQueryExecutorConfig
from .query_executor.dice_structured_output_query_executor_config import DICEStructuredOutputQueryExecutorConfig
from .query_executor.json_mode_query_executor_config import JsonModeQueryExecutorConfig
from .query_executor.structured_output_query_executor_config import StructuredOutputQueryExecutorConfig
from .query_executor.no_pushdown_structured_output_query_executor_config import NoPushdownStructuredOutputQueryExecutorConfig


class SystemConfig(BaseModel):
    query_executor: Union[
        StructuredOutputQueryExecutorConfig,
        JsonModeQueryExecutorConfig,
        DICEJsonModeQueryExecutorConfig,
        DICEStructuredOutputQueryExecutorConfig,
        NoPushdownStructuredOutputQueryExecutorConfig,
    ] = Field(discriminator='kind')
