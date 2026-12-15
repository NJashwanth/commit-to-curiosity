; Merge sort and list churn on pseudo-random numbers.
(define seed 42)
(define (rand)
  (set! seed (modulo (+ (* seed 1103515245) 12345) 2147483648))
  (quotient seed 65536))

(define (random-list n)
  (let loop ((i 0) (acc '()))
    (if (= i n) acc (loop (+ i 1) (cons (rand) acc)))))

(define (merge a b)
  (cond ((null? a) b)
        ((null? b) a)
        ((< (car b) (car a)) (cons (car b) (merge a (cdr b))))
        (else (cons (car a) (merge (cdr a) b)))))

(define (split l a b)
  (if (null? l) (cons a b) (split (cdr l) b (cons (car l) a))))

(define (msort l)
  (if (or (null? l) (null? (cdr l)))
      l
      (let ((halves (split l '() '())))
        (merge (msort (car halves)) (msort (cdr halves))))))

(define (sorted? l)
  (or (null? l) (null? (cdr l))
      (and (<= (car l) (car (cdr l))) (sorted? (cdr l)))))

(define (checksum l)
  (let loop ((l l) (i 1) (s 0))
    (if (null? l) s (loop (cdr l) (+ i 1) (modulo (+ s (* i (car l))) 1000000007)))))

(let loop ((round 1))
  (when (<= round 5)
    (let* ((l (random-list 20000))
           (s (msort l))
           (evens (filter even? s))
           (squares (map (lambda (x) (modulo (* x x) 1000)) evens)))
      (display "round ") (display round)
      (display ": sorted ") (display (sorted? s))
      (display ", min ") (display (car s))
      (display ", max ") (display (car (last-pair s)))
      (display ", evens ") (display (length evens))
      (display ", checksum ") (display (checksum (append squares s)))
      (newline))
    (loop (+ round 1))))
