# Independent vectorized base-R product kernel. Timings are elapsed seconds.
args <- commandArgs(trailingOnly=TRUE)
d <- as.matrix(read.table(args[1], colClasses=rep("numeric",4)))
m <- as.integer(args[2])
loo <- m==0
n <- if (loo) nrow(d) else nrow(d)-m
q <- if (loo) d else tail(d,m)
x <- d[1:n,1]
a <- d[1:n,2]
r <- d[1:n,3]
y <- d[1:n,4]
h <- as.numeric(args[3])
ne <- .25/(as.numeric(args[4])-1)
ord <- c(1, .5^(2:65))
kernel <- function() {
  out <- numeric(nrow(q))
  for (i in seq_along(out)) {
    w <- exp(-.5*((x-q[i,1])/h)^2) * (ne+(.75-ne)*(a==q[i,2])) * ord[1+abs(r-q[i,3])]
    if (loo) w[i] <- 0
    out[i] <- sum(w*y)/sum(w)
  }
  out
}
for (run in 0:7){
  start <- proc.time()[3]
  out <- kernel()
  elapsed <- proc.time()[3]-start
  if(run>0) cat(sprintf("%.17g\n",elapsed))
}
cat(sprintf("%.17g\n",out),sep="")
