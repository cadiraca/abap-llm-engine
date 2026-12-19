CLASS lcl_weight_reader DEFINITION FINAL.
  PUBLIC SECTION.
    INTERFACES zif_llm_weight_reader.
    DATA embedding_reads TYPE i.
    DATA layer_reads TYPE i.
ENDCLASS.
CLASS lcl_weight_reader IMPLEMENTATION.
  METHOD zif_llm_weight_reader~read_tensor.
    IF iv_name = 'model.embed_tokens.weight'.
      ASSERT iv_rows = 1.
      ASSERT iv_start >= 0 AND iv_start < 3.
      embedding_reads = embedding_reads + 1.
      DATA(lt_data) = VALUE zif_llm_tensor=>ty_float_tab(
        ( CONV f( iv_start + 1 ) ) ( CONV f( 1 ) ) ).
      DATA(lt_shape) = COND zif_llm_tensor=>ty_shape( WHEN iv_transpose = abap_true
        THEN VALUE #( ( 2 ) ( 1 ) ) ELSE VALUE #( ( 1 ) ( 2 ) ) ).
      ro_tensor = zcl_llm_tensor=>create_from_float_table( it_data = lt_data it_shape = lt_shape ).
    ELSEIF iv_name CS 'norm.weight'.
      ro_tensor = zcl_llm_tensor=>create_from_float_table(
        it_shape = VALUE #( ( 2 ) ) it_data = VALUE #( ( CONV f( 1 ) ) ( CONV f( 1 ) ) ) ).
    ELSE.
      ASSERT iv_name CP 'model.layers.*'.
      ASSERT iv_transpose = abap_true.
      layer_reads = layer_reads + 1.
      ro_tensor = zcl_llm_tensor=>create_zeros( VALUE #( ( 2 ) ( 2 ) ) ).
    ENDIF.
  ENDMETHOD.
ENDCLASS.

CLASS ltcl_streamed_engine DEFINITION FINAL FOR TESTING
  DURATION SHORT RISK LEVEL HARMLESS.
  PRIVATE SECTION.
    METHODS streamed_logits_and_caches FOR TESTING.
ENDCLASS.
CLASS ltcl_streamed_engine IMPLEMENTATION.
  METHOD streamed_logits_and_caches.
    DATA(lo_engine) = NEW zcl_llm_engine( VALUE #(
      vocab_size = 3 hidden_size = 2 intermediate_size = 2 num_layers = 2
      num_heads = 1 num_kv_heads = 1 head_dim = 2 max_position = 8
      rms_norm_eps = '1E-05' rope_theta = 100000 rope_split = abap_true
      tie_embeddings = abap_true ) ).
    DATA(lo_reader) = NEW lcl_weight_reader( ).
    lo_engine->set_weight_reader( io_reader = lo_reader iv_head_chunk = 1 ).
    DATA lt_caches TYPE zcl_llm_engine=>ty_kv_caches.
    DATA lo_logits TYPE REF TO zif_llm_tensor.
    DO 2 TIMES.
      DATA(lv_position) = sy-index - 1.
      lo_engine->forward_pass(
        EXPORTING it_token_ids = VALUE #( ( 1 ) ) iv_position = lv_position
        CHANGING ct_kv_caches = lt_caches RECEIVING ro_logits = lo_logits ).
      DATA(lv_scale) = 1 / sqrt( CONV f( '2.50001' ) ).
      cl_abap_unit_assert=>assert_true(
        act = xsdbool( abs( lo_logits->get_value( 2 ) - 7 * lv_scale ) < CONV f( '1E-12' ) ) ).
    ENDDO.
    cl_abap_unit_assert=>assert_equals( act = lines( lt_caches ) exp = 2 ).
    LOOP AT lt_caches INTO DATA(ls_cache).
      cl_abap_unit_assert=>assert_equals( act = lines( ls_cache-kv_cache ) exp = 2 ).
    ENDLOOP.
    cl_abap_unit_assert=>assert_equals( act = lo_reader->embedding_reads exp = 8 ).
    cl_abap_unit_assert=>assert_equals( act = lo_reader->layer_reads exp = 28 ).
  ENDMETHOD.
ENDCLASS.
