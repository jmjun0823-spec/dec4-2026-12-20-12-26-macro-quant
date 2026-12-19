# hyean-dec4-double-macro-thin-liquidity-quant

2006~2026년(21년, 5,460영업일) 장기 패널 데이터와 2,000경로 몬테카를로 시뮬레이션을 통해 **「12월 4주차(12/20~26) 증시 전망: 더블 매크로(GDP×PCE)·성탄절 유동성 진공·연말 배당 및 양도세 수급」** 원문의 16대 핵심 명제(`C01~C16`)를 Python과 R로 전수 교차 검증하는 저장소입니다.

## 주요 검증 범위 (16대 명제 전수 감사)
- **출발선 3중고 진단 (`C01~C04`)**: 12/18 코스피 5,150.48(-0.06%) 지지력 및 장중 진폭(2.38%), 마이크론 가이던스 쇼크(-1.69% 미스), BOJ 1.50% 예상 부합 인상 vs 우에다 발언 엔화 변동성, 외국인 5.564조 원 순매도 둔화 반등 조건 검증
- **더블 매크로 3대 시나리오 (`C05~C07`)**: 미국 3분기 GDP 확정치 × 11월 근원 PCE 조합별(골디락스·긴축 재점화·스태그플레이션) 증시·국채금리·달러·금 반응 검증
- **구조적 수급 변수 (`C08~C11`)**: 성탄절 유동성 진공(얇은 호가창) 가짜 돌파 확률 급증, 배당락(12/29) 전 고배당 방어주 유입 vs 대주주 양도세 회피 코스닥 압력, 배당락 주가 조정 검증
- **실전 포트폴리오 & Python-R 교차검증 (`C12~C16`)**: 레버리지 자제·가짜돌파 필터링·현금 20% 버퍼 기반 21년 백테스트 및 2,000경로 Python-R 독립 교차검증

## 실행 방법
```bash
pip install -r requirements.txt
python -m src.pipeline_workflow --output-dir outputs
Rscript r_analytics/dec4_cross_validation.R outputs/mc_dec4_stress_paths.csv outputs
python -m src.pipeline_workflow --output-dir outputs --r-summary outputs/dec4_r_summary.txt
pytest -v
