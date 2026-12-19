" Local host bridge: file I/O and BF16 decoding only. Inference stays in ABAP.
CLASS zcl_llm_file_weights DEFINITION PUBLIC FINAL CREATE PUBLIC.
  PUBLIC SECTION.
    INTERFACES zif_llm_weight_reader.
ENDCLASS.
CLASS zcl_llm_file_weights IMPLEMENTATION.
  METHOD zif_llm_weight_reader~read_tensor.
    WRITE '@KERNEL ro_tensor.set(await globalThis.llmWeightReader.readTensor(iv_name.get(), iv_start.get(), iv_rows.get(), iv_transpose.get() === "X"));'.
  ENDMETHOD.
ENDCLASS.
