"""실행: python -m owc_client"""

if __name__ == "__main__":
    # 분석을 나눠 맡는 프로세스가 화면 코드까지 읽지 않게 여기서 불러온다
    import sys

    from owc_client.app import main

    sys.exit(main())
