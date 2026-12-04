-- @criterion: INC-1
WITH inc_1 AS (
  SELECT * FROM seer_base
  WHERE Sex = '2'
), inc_2 AS (
  -- @criterion: INC-2
  SELECT * FROM inc_1
  WHERE Age_at_diagnosis >= 40
), inc_3 AS (
  -- @criterion: INC-3
  SELECT * FROM inc_2
  WHERE Tumor_Size_Summary_2016 BETWEEN 10 AND 50
), inc_4 AS (
  -- @criterion: INC-4
  SELECT * FROM inc_3
  WHERE RX_Summ_Surg_Prim_Site_1998 IN ('020','021','022')
), inc_5 AS (
  -- @criterion: INC-5
  SELECT * FROM inc_4
  WHERE Monthsfromdiagnosisto_treatment BETWEEN 0 AND 6
), exc_1 AS (
  -- @criterion: EXC-1
  SELECT * FROM inc_5
  WHERE Behavior_code_ICD_O_3 = '3'
), exc_2 AS (
  -- @criterion: EXC-2
  SELECT * FROM exc_1
  WHERE EOD_10_extent_1988_2003 IS NOT NULL AND EOD_10_extent_1988_2003 <> '99'
)
SELECT * FROM exc_2;
