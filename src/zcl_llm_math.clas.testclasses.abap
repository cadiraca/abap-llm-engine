CLASS ltcl_math DEFINITION FINAL FOR TESTING
  DURATION SHORT RISK LEVEL HARMLESS.
  PRIVATE SECTION.
    METHODS silu_reference FOR TESTING.
    METHODS softmax_large_logits FOR TESTING.
    METHODS rms_norm_reference FOR TESTING.
    METHODS split_half_rope FOR TESTING.
    METHODS assert_close IMPORTING act TYPE f exp TYPE f.
ENDCLASS.

CLASS ltcl_math IMPLEMENTATION.
  METHOD split_half_rope.
    DATA(lo_q) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 4 ) )
      it_data = VALUE #( ( CONV f( 1 ) ) ( CONV f( 2 ) ) ( CONV f( 3 ) ) ( CONV f( 4 ) ) ) ).
    DATA(lo_k) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 4 ) )
      it_data = VALUE #( ( CONV f( 4 ) ) ( CONV f( 3 ) ) ( CONV f( 2 ) ) ( CONV f( 1 ) ) ) ).
    zcl_llm_math=>rope( io_q = lo_q io_k = lo_k iv_position = 1 iv_head_dim = 4
      iv_theta = CONV f( 10000 ) iv_split_half = abap_true ).
    assert_close( act = lo_q->get_value( 0 ) exp = CONV f( '-1.9841106485555495' ) ).
    assert_close( act = lo_q->get_value( 1 ) exp = CONV f( '1.959900667496664' ) ).
    assert_close( act = lo_k->get_value( 2 ) exp = CONV f( '4.4464885509678655' ) ).
  ENDMETHOD.

  METHOD assert_close.
    cl_abap_unit_assert=>assert_true(
      act = xsdbool( abs( act - exp ) < CONV f( '1E-12' ) )
      msg = |Actual { act }, expected { exp }| ).
  ENDMETHOD.

  METHOD silu_reference.
    assert_close(
      act = zcl_llm_math=>silu( CONV f( 1 ) ) exp = CONV f( '0.7310585786300049' ) ).
    assert_close(
      act = zcl_llm_math=>silu( CONV f( -1 ) ) exp = CONV f( '-0.2689414213699951' ) ).
  ENDMETHOD.

  METHOD softmax_large_logits.
    DATA(lo_input) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 3 ) )
      it_data = VALUE #( ( CONV f( 1001 ) ) ( CONV f( 1002 ) ) ( CONV f( 1003 ) ) ) ).
    DATA(lo_result) = zcl_llm_math=>softmax( lo_input ).
    assert_close(
      act = lo_result->get_value( 0 ) exp = CONV f( '0.09003057317038046' ) ).
    assert_close(
      act = lo_result->get_value( 2 ) exp = CONV f( '0.6652409557748218' ) ).
  ENDMETHOD.

  METHOD rms_norm_reference.
    DATA(lo_input) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 3 ) )
      it_data = VALUE #( ( CONV f( 1 ) ) ( CONV f( 2 ) ) ( CONV f( 3 ) ) ) ).
    DATA(lo_weight) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 3 ) )
      it_data = VALUE #( ( CONV f( 1 ) ) ( CONV f( 1 ) ) ( CONV f( 1 ) ) ) ).
    DATA(lo_result) = zcl_llm_math=>rms_norm( io_tensor = lo_input io_weight = lo_weight ).
    assert_close(
      act = lo_result->get_value( 0 ) exp = CONV f( '0.4629095539120194' ) ).
    assert_close(
      act = lo_result->get_value( 2 ) exp = CONV f( '1.3887286617360581' ) ).
  ENDMETHOD.
ENDCLASS.
