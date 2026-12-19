" Local fixture exercising production transformer code with nonzero weights.
" Hidden 4, intermediate 6, two query heads, one KV head, head dimension 2.
CLASS zcl_llm_offstack DEFINITION PUBLIC FINAL CREATE PRIVATE.
  PUBLIC SECTION.
    TYPES:
      BEGIN OF ty_result,
        first TYPE zif_llm_tensor=>ty_float_tab,
        second TYPE zif_llm_tensor=>ty_float_tab,
        cache_entries TYPE i,
      END OF ty_result.
    CLASS-METHODS run RETURNING VALUE(rs_result) TYPE ty_result.
  PRIVATE SECTION.
    CLASS-METHODS matrix
      IMPORTING iv_rows TYPE i iv_cols TYPE i iv_seed TYPE i
      RETURNING VALUE(ro_tensor) TYPE REF TO zif_llm_tensor.
ENDCLASS.

CLASS zcl_llm_offstack IMPLEMENTATION.
  METHOD matrix.
    DATA lt_values TYPE zif_llm_tensor=>ty_float_tab.
    DATA(lv_count) = iv_rows * iv_cols.
    DO lv_count TIMES.
      APPEND CONV f( ( sy-index - 1 + iv_seed ) MOD 11 - 5 ) * CONV f( '0.025' ) TO lt_values.
    ENDDO.
    ro_tensor = zcl_llm_tensor=>create_from_float_table(
      it_data = lt_values it_shape = VALUE #( ( iv_rows ) ( iv_cols ) ) ).
  ENDMETHOD.

  METHOD run.
    DATA(lo_block) = NEW zcl_llm_transformer_block(
      iv_layer_index = 0
      is_config = VALUE #(
        hidden_size = 4 intermediate_size = 6 num_heads = 2 num_kv_heads = 1
        head_dim = 2 rms_norm_eps = '1E-05' ) ).
    DATA(lo_norm) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 4 ) )
      it_data = VALUE #( ( CONV f( 1 ) ) ( CONV f( '1.05' ) )
                        ( CONV f( '1.1' ) ) ( CONV f( '1.15' ) ) ) ).
    lo_block->set_weights(
      io_input_norm = lo_norm io_post_norm = lo_norm
      io_wq = matrix( iv_rows = 4 iv_cols = 4 iv_seed = 1 )
      io_wk = matrix( iv_rows = 4 iv_cols = 2 iv_seed = 2 )
      io_wv = matrix( iv_rows = 4 iv_cols = 2 iv_seed = 3 )
      io_wo = matrix( iv_rows = 4 iv_cols = 4 iv_seed = 4 )
      io_gate_proj = matrix( iv_rows = 4 iv_cols = 6 iv_seed = 5 )
      io_up_proj = matrix( iv_rows = 4 iv_cols = 6 iv_seed = 6 )
      io_down_proj = matrix( iv_rows = 6 iv_cols = 4 iv_seed = 7 ) ).
    DATA lt_cache TYPE zcl_llm_attention=>ty_kv_cache.
    DATA(lo_x) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 4 ) )
      it_data = VALUE #( ( CONV f( '0.2' ) ) ( CONV f( '-0.1' ) )
                        ( CONV f( '0.3' ) ) ( CONV f( '0.4' ) ) ) ).
    DATA lo_output TYPE REF TO zif_llm_tensor.
    lo_block->forward(
      EXPORTING io_x = lo_x iv_position = 0
      CHANGING ct_kv_cache = lt_cache RECEIVING ro_output = lo_output ).
    rs_result-first = lo_output->get_data( ).
    lo_x = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 4 ) )
      it_data = VALUE #( ( CONV f( '0.1' ) ) ( CONV f( '0.4' ) )
                        ( CONV f( '-0.2' ) ) ( CONV f( '0.25' ) ) ) ).
    lo_block->forward(
      EXPORTING io_x = lo_x iv_position = 1
      CHANGING ct_kv_cache = lt_cache RECEIVING ro_output = lo_output ).
    rs_result-second = lo_output->get_data( ).
    rs_result-cache_entries = lines( lt_cache ).
  ENDMETHOD.
ENDCLASS.
