CLASS ltcl_tiny_block DEFINITION FINAL FOR TESTING
  DURATION SHORT RISK LEVEL HARMLESS.
  PRIVATE SECTION.
    METHODS two_positions_match_reference FOR TESTING.
ENDCLASS.

CLASS ltcl_tiny_block IMPLEMENTATION.
  METHOD two_positions_match_reference.
    " Expected values generated independently by tools/offstack/reference.py.
    DATA(ls_result) = zcl_llm_offstack=>run( ).
    DATA(lt_first) = VALUE zif_llm_tensor=>ty_float_tab(
      ( CONV f( '0.19851114550063803' ) ) ( CONV f( '-0.07764553768784628' ) )
      ( CONV f( '0.34619777912366945' ) ) ( CONV f( '0.38921781293038665' ) ) ).
    DATA(lt_second) = VALUE zif_llm_tensor=>ty_float_tab(
      ( CONV f( '0.09860579079359044' ) ) ( CONV f( '0.4162531222145991' ) )
      ( CONV f( '-0.16609954636439234' ) ) ( CONV f( '0.24812831393735463' ) ) ).
    cl_abap_unit_assert=>assert_equals( act = lines( ls_result-first ) exp = 4 ).
    cl_abap_unit_assert=>assert_equals( act = lines( ls_result-second ) exp = 4 ).
    cl_abap_unit_assert=>assert_equals( act = ls_result-cache_entries exp = 2 ).
    LOOP AT lt_first INTO DATA(lv_expected).
      DATA(lv_index) = sy-tabix.
      cl_abap_unit_assert=>assert_true(
        act = xsdbool( abs( ls_result-first[ lv_index ] - lv_expected ) < CONV f( '1E-12' ) )
        msg = |First position, component { lv_index }| ).
    ENDLOOP.
    LOOP AT lt_second INTO lv_expected.
      lv_index = sy-tabix.
      cl_abap_unit_assert=>assert_true(
        act = xsdbool( abs( ls_result-second[ lv_index ] - lv_expected ) < CONV f( '1E-12' ) )
        msg = |Second position, component { lv_index }| ).
    ENDLOOP.
  ENDMETHOD.
ENDCLASS.
