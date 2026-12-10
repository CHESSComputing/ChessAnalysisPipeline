#F test_scan.spec
#E 1700000000
#O0  samx  samy
#o0 samx samy

#S 1  ascan samx 0.0 1.0 1 1.0
#D Mon Jan  1 00:00:00 2024
#T 1.0  (Seconds)
#P0 0.0 5.0
#N 3
#L  samx  det  clock
0.0 10.0 1.0
1.0 20.0 2.0

#S 2  ascan samy 2.0 3.0 1 1.0
#D Tue Jan  2 00:00:00 2024
#T 1.0  (Seconds)
#P0 0.0 2.0
#N 3
#L  samy  det  clock
2.0 30.0 3.0
3.0 40.0 4.0
