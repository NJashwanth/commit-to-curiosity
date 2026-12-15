; A long-lived hash table (a vector of association lists) that keeps
; receiving freshly allocated entries: old objects pointing at young ones,
; which is exactly what a generational collector's write barrier is for.
(define size 4099)
(define table (make-vector size '()))

(define (hash-key k) (modulo (* k 2654435761) size))

(define (table-put! k v)
  (let* ((i (hash-key k)) (bucket (vector-ref table i)) (hit (assv k bucket)))
    (if hit
        (set-cdr! hit v)
        (vector-set! table i (cons (cons k v) bucket)))))

(define (table-get k)
  (let ((hit (assv k (vector-ref table (hash-key k)))))
    (if hit (cdr hit) #f)))

(define (table-count)
  (let loop ((i 0) (n 0))
    (if (= i size) n (loop (+ i 1) (+ n (length (vector-ref table i)))))))

(let loop ((k 0))
  (when (< k 60000)
    (table-put! k (list k (* k k)))
    (loop (+ k 1))))

; Overwrite every third value with a new list, then check them all.
(let loop ((k 0))
  (when (< k 60000)
    (table-put! k (list 'updated k))
    (loop (+ k 3))))

(define (verify)
  (let loop ((k 0) (bad 0))
    (if (= k 60000)
        bad
        (let ((v (table-get k)))
          (loop (+ k 1)
                (if (if (= (modulo k 3) 0)
                        (equal? v (list 'updated k))
                        (equal? v (list k (* k k))))
                    bad
                    (+ bad 1)))))))

(display "entries: ") (display (table-count)) (newline)
(display "mismatches: ") (display (verify)) (newline)
(display "key 59999: ") (display (table-get 59999)) (newline)
(display "key 59997: ") (display (table-get 59997)) (newline)
(display "missing key: ") (display (table-get 123456)) (newline)
