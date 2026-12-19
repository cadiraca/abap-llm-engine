" Local subset required by the sampler; Park-Miller seeded generator.
CLASS cl_abap_random_float DEFINITION PUBLIC FINAL CREATE PRIVATE.
  PUBLIC SECTION.
    CLASS-METHODS create IMPORTING seed TYPE i OPTIONAL
      RETURNING VALUE(ro_random) TYPE REF TO cl_abap_random_float.
    METHODS get_next RETURNING VALUE(rv_value) TYPE f.
  PRIVATE SECTION.
    DATA mv_seed TYPE i.
ENDCLASS.
CLASS cl_abap_random_float IMPLEMENTATION.
  METHOD create.
    CREATE OBJECT ro_random.
    ro_random->mv_seed = COND #( WHEN seed > 0 AND seed < 2147483647 THEN seed ELSE 1 ).
  ENDMETHOD.
  METHOD get_next.
    DATA(lv_next) = CONV int8( mv_seed ) * 16807 MOD 2147483647.
    mv_seed = CONV i( lv_next ).
    rv_value = CONV f( mv_seed ) / CONV f( 2147483647 ).
  ENDMETHOD.
ENDCLASS.
