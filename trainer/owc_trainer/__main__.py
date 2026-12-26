"""실행: python -m owc_trainer"""

import sys

if __name__ == "__main__":
    # 영상 분석이 띄우는 작업 프로세스도 이 파일을 읽으므로 화면은 여기 안에서만 불러온다
    from owc_trainer.app import main

    sys.exit(main())
