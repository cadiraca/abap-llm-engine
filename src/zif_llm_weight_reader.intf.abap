INTERFACE zif_llm_weight_reader PUBLIC.
  " Read rows in checkpoint [output,input] orientation; transpose for matmul.
  " A zero row count reads remaining rows. Readers must not cache tensors.
  METHODS read_tensor
    IMPORTING iv_name TYPE string
              iv_start TYPE i DEFAULT 0
              iv_rows TYPE i DEFAULT 0
              iv_transpose TYPE abap_bool DEFAULT abap_false
    RETURNING VALUE(ro_tensor) TYPE REF TO zif_llm_tensor.
ENDINTERFACE.
