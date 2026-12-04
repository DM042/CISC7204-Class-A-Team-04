d <- read.csv("outputs/occupation_composition.csv")
out <- "outputs"
groups <- c("Low","Mid","High")
families <- c("Service","Manual production and transport","Management and business","Office support","STEM","Other")
pal <- c("#117987","#BACBD5","#193B55","#5886A2","#8BAFBE","#DFE6EA")
mat <- function(col) {
 m <- sapply(groups,function(g) sapply(families,function(f){
  v<-d[d$exposure==g & d$family==f,col]
  if(length(v))v else 0
 }))
 rownames(m)<-families
 colnames(m)<-c("Low","Middle","High")
 m
}
png(file.path(out,"composition.png"),width=1500,height=850,res=190)
par(mar=c(7,4.5,1,1),family="sans",las=1)
m<-mat("share_pct")
barplot(m,col=pal,border=NA,ylim=c(0,100),ylab="Share of valid-hours workers (%)")
legend("bottom",legend=c("Service","Manual / production / transport","Management / business","Office support","STEM","Other"),
       fill=pal,ncol=2,bty="n",inset=c(0,-0.5),xpd=TRUE,cex=.9)
dev.off()
m<-mat("contribution_pp")
tot<-colSums(m)
serv<-m[1,]
shares<-mat("share_pct")[1,]/100
others<-(tot-serv)/(1-shares)
png(file.path(out,"rates.png"),width=1500,height=850,res=190)
par(mar=c(4.4,4.5,1,1),family="sans",las=1)
service_rates <- sapply(groups, function(g) {
  value <- d[d$exposure == g & d$family == "Service", "within_rate_pct"]
  if (length(value)) value else NA_real_
})
v<-rbind(service_rates,others)
p<-barplot(v,beside=TRUE,col=c("#117987","#193B55"),border=NA,names.arg=c("Low","Middle","High"),
          ylim=c(0,40),ylab="Usual part-time rate (%)")
text(p,v+1,ifelse(is.na(v),"",sprintf("%.2f",v)),cex=.9)
text(p[1,3],2,"No service\nrecords",cex=.85)
legend("topright",legend=c("Service","All other families"),fill=c("#117987","#193B55"),bty="n")
dev.off()
png(file.path(out,"contribution.png"),width=1500,height=850,res=190)
par(mar=c(4.4,4.5,1,1),family="sans",las=1)
v<-rbind(serv,tot-serv)
p<-barplot(v,col=c("#117987","#193B55"),border=NA,names.arg=c("Low","Middle","High"),
          ylim=c(0,23),ylab="Contribution to group part-time rate (pp)")
text(p,tot+1,sprintf("%.2f%%",tot))
text(p[1:2],serv[1:2]/2,sprintf("%.2f",serv[1:2]),col="white")
legend("topright",legend=c("Service","All other families"),fill=c("#117987","#193B55"),bty="n")
dev.off()
