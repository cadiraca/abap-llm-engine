CLASS ltcl_tensor DEFINITION FINAL FOR TESTING
  DURATION SHORT RISK LEVEL HARMLESS.
  PRIVATE SECTION.
    METHODS rectangular_matmul FOR TESTING.
    METHODS crosses_tile_boundary FOR TESTING.
    METHODS reshape_slice_preserve_source FOR TESTING.
    METHODS fractional_element_ops FOR TESTING.
ENDCLASS.

CLASS ltcl_tensor IMPLEMENTATION.
  METHOD fractional_element_ops.
    DATA(lo_a) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 2 ) )
      it_data = VALUE #( ( CONV f( '0.25' ) ) ( CONV f( '-0.5' ) ) ) ).
    DATA(lo_b) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 2 ) )
      it_data = VALUE #( ( CONV f( '0.5' ) ) ( CONV f( '0.25' ) ) ) ).
    DATA(lo_product) = lo_a->multiply_elementwise( lo_b ).
    DATA(lo_scaled) = lo_a->scale( CONV f( '0.5' ) ).
    cl_abap_unit_assert=>assert_equals(
      act = lo_product->get_data( )
      exp = VALUE zif_llm_tensor=>ty_float_tab( ( CONV f( '0.125' ) ) ( CONV f( '-0.125' ) ) ) ).
    cl_abap_unit_assert=>assert_equals(
      act = lo_scaled->get_data( )
      exp = VALUE zif_llm_tensor=>ty_float_tab( ( CONV f( '0.125' ) ) ( CONV f( '-0.25' ) ) ) ).
    cl_abap_unit_assert=>assert_equals( act = lo_a->get_value( 0 ) exp = CONV f( '0.25' ) ).
  ENDMETHOD.

  METHOD rectangular_matmul.
    DATA(lo_a) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 2 ) ( 3 ) )
      it_data = VALUE #( ( CONV f( 1 ) ) ( CONV f( 2 ) ) ( CONV f( 3 ) )
                        ( CONV f( 4 ) ) ( CONV f( 5 ) ) ( CONV f( 6 ) ) ) ).
    DATA(lo_b) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 3 ) ( 2 ) )
      it_data = VALUE #( ( CONV f( 7 ) ) ( CONV f( 8 ) ) ( CONV f( 9 ) )
                        ( CONV f( 10 ) ) ( CONV f( 11 ) ) ( CONV f( 12 ) ) ) ).
    DATA(lo_result) = lo_a->matmul( lo_b ).
    cl_abap_unit_assert=>assert_equals(
      act = lo_result->get_shape( ) exp = VALUE zif_llm_tensor=>ty_shape( ( 2 ) ( 2 ) ) ).
    cl_abap_unit_assert=>assert_equals(
      act = lo_result->get_data( )
      exp = VALUE zif_llm_tensor=>ty_float_tab(
        ( CONV f( 58 ) ) ( CONV f( 64 ) ) ( CONV f( 139 ) ) ( CONV f( 154 ) ) ) ).
  ENDMETHOD.

  METHOD crosses_tile_boundary.
    DATA lt_a TYPE zif_llm_tensor=>ty_float_tab.
    DATA lt_b TYPE zif_llm_tensor=>ty_float_tab.
    DO 33 TIMES.
      APPEND CONV f( sy-index ) TO lt_a.
      APPEND CONV f( 1 ) TO lt_b.
    ENDDO.
    DATA(lo_a) = zcl_llm_tensor=>create_from_float_table(
      it_data = lt_a it_shape = VALUE #( ( 1 ) ( 33 ) ) ).
    DATA(lo_b) = zcl_llm_tensor=>create_from_float_table(
      it_data = lt_b it_shape = VALUE #( ( 33 ) ( 1 ) ) ).
    DATA(lo_result) = lo_a->matmul( lo_b ).
    cl_abap_unit_assert=>assert_equals( act = lo_result->get_value( 0 ) exp = CONV f( 561 ) ).
  ENDMETHOD.

  METHOD reshape_slice_preserve_source.
    DATA(lo_source) = zcl_llm_tensor=>create_from_float_table(
      it_shape = VALUE #( ( 4 ) )
      it_data = VALUE #( ( CONV f( 1 ) ) ( CONV f( 2 ) ) ( CONV f( 3 ) ) ( CONV f( 4 ) ) ) ).
    DATA(lo_reshaped) = lo_source->reshape( VALUE #( ( 2 ) ( 2 ) ) ).
    DATA(lo_slice) = lo_reshaped->slice( iv_start = 1 iv_length = 2 ).
    lo_reshaped->set_value( iv_index = 0 iv_value = CONV f( 99 ) ).
    cl_abap_unit_assert=>assert_equals( act = lo_source->get_value( 0 ) exp = CONV f( 1 ) ).
    cl_abap_unit_assert=>assert_equals(
      act = lo_slice->get_data( )
      exp = VALUE zif_llm_tensor=>ty_float_tab( ( CONV f( 2 ) ) ( CONV f( 3 ) ) ) ).
  ENDMETHOD.
ENDCLASS.
